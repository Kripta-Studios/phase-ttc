"""Measure one train-only GARL visual_lhr epoch on the exact frozen P cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler

EXPECTED_ROWS = 53_890
EXPECTED_SEQUENCES = 24
EXPECTED_TOKEN_SET_SHA256 = "c1f8cb1dd6328b94065dab202b324c9ffe5803ad0d33371806a8162dcdfdfeb5"
EXPECTED_RELEASE_COMMIT = "256661242b8a7f5e56aa3c1c02348b30f6e89de6"
EXPECTED_CONFIG_SHA256 = "ff09557e8526c94b1a654d03e4291adb0dfa8e0e1877ff6709a56e6b45af12b4"
KNOWN_WINDOWS_CONFIG_SHA256 = "fe281849d742425d5f8d0705e75b68ac78cbf169918ff8d1ca05a002bb789938"


def _runtime_identity() -> dict[str, str]:
    """Return reproducibility fields without exposing a provider hostname."""
    return {
        "host": "runpod_host_redacted",
        "platform": platform.system(),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_release_config(path: Path) -> dict[str, str]:
    """Validate official Git blob bytes while tolerating checkout CRLF conversion."""

    payload = path.read_bytes()
    raw_sha256 = hashlib.sha256(payload).hexdigest()
    normalized_sha256 = hashlib.sha256(payload.replace(b"\r\n", b"\n")).hexdigest()
    if normalized_sha256 != EXPECTED_CONFIG_SHA256:
        raise ValueError("official visual_lhr config differs")
    return {
        "path": "configs/ablation/visual_lhr.yaml",
        "git_blob_lf_sha256": EXPECTED_CONFIG_SHA256,
        "checkout_raw_sha256": raw_sha256,
        "checkout_newlines": "CRLF" if b"\r\n" in payload else "LF",
        "known_windows_crlf_sha256": KNOWN_WINDOWS_CONFIG_SHA256,
    }


def state_dict_sha256(state: dict[str, torch.Tensor]) -> str:
    """Hash a model state with names, dtypes, shapes and canonical CPU bytes."""

    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def sampler_order_sha256(sampler: Iterable[list[int]]) -> tuple[str, int, int]:
    """Hash exact batch boundaries and global dataset indices in execution order."""

    digest = hashlib.sha256()
    batches = 0
    examples = 0
    for batch in sampler:
        values = np.asarray(batch, dtype=np.int64)
        digest.update(np.asarray([len(values)], dtype=np.int64).tobytes())
        digest.update(values.tobytes())
        batches += 1
        examples += len(values)
    return digest.hexdigest(), batches, examples


def validate_manifest(manifest_path: Path, *, verify_shards: bool = True) -> dict[str, Any]:
    """Reject any cache outside the exact P population or frozen preprocessing."""

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("artifact_type") != "phase_ttc_garl_p_visual_cache_v1"
        or manifest.get("status") != "COMPLETE"
        or manifest.get("release_commit") != EXPECTED_RELEASE_COMMIT
        or int(manifest.get("rows", -1)) != EXPECTED_ROWS
        or int(manifest.get("sequences", -1)) != EXPECTED_SEQUENCES
        or manifest.get("sample_token_set_sha256") != EXPECTED_TOKEN_SET_SHA256
        or manifest.get("h_v_supervision_read") is not False
    ):
        raise ValueError("GARL P cache manifest differs from frozen admission")
    shards = manifest.get("shards")
    if not isinstance(shards, list) or sum(int(item["rows"]) for item in shards) != EXPECTED_ROWS:
        raise ValueError("GARL P cache shard coverage differs")
    if verify_shards:
        for item in shards:
            path = manifest_path.parent / str(item["path"])
            if not path.is_file() or _sha256(path) != item["sha256"]:
                raise ValueError(f"GARL P cache shard hash differs: {item['path']}")
    return manifest


class VisualPCache(Dataset[dict[str, Any]]):
    """Lazy one-active-shard dataset for the admitted visual-only cache."""

    def __init__(self, manifest_path: Path, manifest: dict[str, Any]) -> None:
        self.root = manifest_path.parent
        self.shards = list(manifest["shards"])
        self.entries: list[tuple[int, int]] = []
        for shard_index, item in enumerate(self.shards):
            self.entries.extend((shard_index, local) for local in range(int(item["rows"])))
        self._active_index: int | None = None
        self._active: dict[str, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.entries)

    def shard_index(self, index: int) -> int:
        return self.entries[index][0]

    def __getitem__(self, index: int) -> dict[str, Any]:
        shard_index, local = self.entries[index]
        if self._active_index != shard_index:
            path = self.root / str(self.shards[shard_index]["path"])
            with np.load(path, allow_pickle=False) as stored:
                self._active = {name: stored[name] for name in stored.files}
            self._active_index = shard_index
        if self._active is None:
            raise RuntimeError("GARL P cache has no active shard")
        values = self._active
        return {
            "rgb": torch.from_numpy(values["rgb_f16"][local].astype(np.float32)),
            "ttc": torch.as_tensor(values["ttc_s"][local], dtype=torch.float32),
            "visible_height": torch.from_numpy(values["visible_height"][local].astype(np.float32)),
            "sample_token": str(values["sample_token"][local]),
        }


class ShardBatchSampler(Sampler[list[int]]):
    """Shuffle exact P rows while keeping decompressions local to one shard."""

    def __init__(self, dataset: VisualPCache, *, batch_size: int, seed: int) -> None:
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.groups: dict[int, list[int]] = {}
        for index in range(len(dataset)):
            self.groups.setdefault(dataset.shard_index(index), []).append(index)

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed)
        shard_order = list(self.groups)
        rng.shuffle(shard_order)
        for shard in shard_order:
            values = list(self.groups[shard])
            rng.shuffle(values)
            for start in range(0, len(values), self.batch_size):
                yield values[start : start + self.batch_size]

    def __len__(self) -> int:
        return sum(math.ceil(len(values) / self.batch_size) for values in self.groups.values())


def _release_head(release_root: Path) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={release_root.resolve().as_posix()}",
            "-C",
            str(release_root),
            "rev-parse",
            "HEAD",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def run_epoch(
    *,
    release_root: Path,
    manifest_path: Path,
    output_dir: Path,
    seed: int,
    batch_size: int,
    expected_gpu_substring: str,
) -> dict[str, Any]:
    """Execute exactly one epoch; no validation source is constructed."""

    if seed != 7 or batch_size != 128:
        raise ValueError("frozen GARL cost pilot requires seed=7 and batch_size=128")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exclusive single CUDA device is required for GARL cost pilot")
    gpu_name = torch.cuda.get_device_name(0)
    if expected_gpu_substring.lower() not in gpu_name.lower():
        raise RuntimeError(
            f"GARL cost pilot requires GPU matching {expected_gpu_substring!r}, got {gpu_name!r}"
        )
    manifest = validate_manifest(manifest_path)
    config_path = release_root / "configs/ablation/visual_lhr.yaml"
    if _release_head(release_root) != EXPECTED_RELEASE_COMMIT:
        raise ValueError("official GARL checkout commit differs")
    config_receipt = validate_release_config(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["training_settings"]["batch_size"] = batch_size
    config["training_settings"]["num_threads"] = 0
    config["training_settings"]["total_epochs"] = 1
    sys.path.insert(0, str(release_root))
    from garl_ttc.engine.trainer import prepare_optimizer  # type: ignore[reportMissingImports]
    from garl_ttc.models import TTCNetwork  # type: ignore[reportMissingImports]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    dataset = VisualPCache(manifest_path, manifest)
    sampler = ShardBatchSampler(dataset, batch_size=batch_size, seed=seed)
    order_sha256, planned_updates, planned_examples = sampler_order_sha256(sampler)
    if planned_updates != 422 or planned_examples != EXPECTED_ROWS:
        raise RuntimeError("GARL cost-pilot sampler coverage differs")
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=True)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)
    model = TTCNetwork(config, is_train=True).to(device).train()
    optimizer, scheduler = prepare_optimizer(model, config)
    if (
        str(model.pred_mode) != "height_ratio"
        or float(model.dT) != 0.1
        or not isinstance(optimizer, torch.optim.Adam)
        or float(optimizer.param_groups[0]["lr"]) != 0.001
        or float(optimizer.param_groups[0]["weight_decay"]) != 0.0
    ):
        raise ValueError("official GARL model/loss/update contract differs")
    initial_model_state_sha256 = state_dict_sha256(model.state_dict())
    output_dir.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    examples = 0
    updates = 0
    for batch in loader:
        rgb = cast(torch.Tensor, batch["rgb"]).to(device, non_blocking=True)
        data = rgb.reshape(len(rgb), 6, 128, 128)
        target = cast(torch.Tensor, batch["ttc"]).to(device, non_blocking=True)
        visible = cast(torch.Tensor, batch["visible_height"]).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        _, _, losses, _ = model.forward_train(
            data,
            target,
            visible_height_target=visible,
            mask_target=None,
            use_mask_supervison=[False] * len(target),
            epoch_idx=1,
        )
        total = torch.stack(list(losses.values())).sum()
        total.backward()
        optimizer.step()
        loss_sum += total.detach().to(dtype=torch.float64) * len(target)
        examples += len(target)
        updates += 1
        if updates % 50 == 0:
            print(json.dumps({"updates": updates, "examples": examples}), flush=True)
    scheduler.step()
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    final_model_state_sha256 = state_dict_sha256(model.state_dict())
    loss_sum_value = float(loss_sum.cpu())
    if not math.isfinite(loss_sum_value):
        raise FloatingPointError("official GARL cost-pilot epoch objective is nonfinite")
    if examples != EXPECTED_ROWS or updates != len(sampler):
        raise RuntimeError("GARL cost-pilot epoch coverage differs")
    checkpoint = output_dir / "garl_visual_lhr_p_epoch1.pt"
    torch.save(model.state_dict(), checkpoint)
    result = {
        "schema": "phase_ttc_garl_p_one_epoch_cost_v1",
        "status": "COMPLETE_ONE_P_ONLY_EPOCH",
        "release_commit": EXPECTED_RELEASE_COMMIT,
        "release_config_sha256": EXPECTED_CONFIG_SHA256,
        "release_config_provenance": config_receipt,
        "cache_manifest_sha256": _sha256(manifest_path),
        "sample_token_set_sha256": EXPECTED_TOKEN_SET_SHA256,
        "train_rows": examples,
        "train_sequences": EXPECTED_SEQUENCES,
        "updates": updates,
        "batch_size": batch_size,
        "seed": seed,
        "sampler_order_sha256": order_sha256,
        "initial_model_state_sha256": initial_model_state_sha256,
        "final_model_state_sha256": final_model_state_sha256,
        "epochs": 1,
        "validation_source_opened": False,
        "h_v_targets_read": False,
        "precision_evaluated": False,
        "wall_seconds": elapsed,
        "rows_per_second": examples / elapsed,
        "updates_per_second": updates / elapsed,
        "mean_training_objective": loss_sum_value / examples,
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(device)),
        "gpu_name": gpu_name,
        **_runtime_identity(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "upstream_declared_runtime": "Python>=3.8,<3.11; torch1.12.1+cu113",
        "runtime_comparability": (
            "pilot runs unchanged upstream model/loss under repository torch runtime; wall "
            "time is not an upstream-cu113 benchmark"
        ),
        "update_contract": {
            "model": "upstream garl_ttc.models.TTCNetwork",
            "prediction_mode": "height_ratio",
            "loss_epoch_1": "upstream forward_train visible_height SmoothL1",
            "optimizer": "upstream prepare_optimizer Adam",
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "scheduler_step_after_epoch": True,
            "equivalence": "same upstream model, forward_train, optimizer factory and order",
            "sampling_difference": (
                "shard-local seeded shuffle replaces upstream global DataLoader shuffle to avoid "
                "reopening compressed shards; every P row appears exactly once"
            ),
            "batch_boundaries": (
                "422 updates: two batches per each of 210 full 256-row shards, then "
                "128+2 for final 130-row shard"
            ),
            "scope": "port-specific one-epoch cost pilot; not an official endpoint score",
        },
        "source_sha256": {
            "model": _sha256(release_root / "garl_ttc/models/ttc_network.py"),
            "trainer": _sha256(release_root / "garl_ttc/engine/trainer.py"),
            "config": _sha256(config_path),
            "port_runner": _sha256(Path(__file__)),
        },
        "started_utc": started_utc,
        "completed_utc": datetime.now(UTC).isoformat(),
        "checkpoint_sha256": _sha256(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
    }
    (output_dir / "GARL_P_EPOCH_RECEIPT.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--expected-gpu", default="4090")
    args = parser.parse_args()
    result = run_epoch(
        release_root=args.release_root,
        manifest_path=args.cache_manifest,
        output_dir=args.output_dir,
        seed=args.seed,
        batch_size=args.batch_size,
        expected_gpu_substring=args.expected_gpu,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
