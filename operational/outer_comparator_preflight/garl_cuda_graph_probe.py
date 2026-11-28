"""Opt-in GARL B128 eager versus CUDA Graph forward/backward probe.

This module is deliberately separate from the sealed epoch runner.  It performs
technical optimizer steps on two disposable, identically initialized models and
never writes a checkpoint or edits the training cache.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import traceback
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
import yaml
from torch import Tensor, nn

from .garl_p_epoch import (
    EXPECTED_CONFIG_SHA256,
    EXPECTED_RELEASE_COMMIT,
    _release_head,
    _sha256,
)
from .garl_p_visual_cache import _canonical_sha256

SCHEMA = "phase_ttc_garl_cuda_graph_b128_probe_v1"
EXPECTED_CONFIG_BLOB = "9462d7e06210e38426f731a3837eb65bcba30aeb"
EXPECTED_MODEL_BLOB = "0674310808fe0281a43e9dc97ab3c7c65059a25a"
REQUIRED_ARRAYS = {
    "rgb_f16",
    "ttc_s",
    "visible_height",
    "delta_t_s",
    "sequence_id",
    "sample_token",
}


def validate_config_bytes(data: bytes, expected_sha256: str) -> dict[str, Any]:
    """Accept the frozen YAML across Git LF/Windows CRLF checkout normalization only."""

    import hashlib

    raw_sha256 = hashlib.sha256(data).hexdigest()
    canonical_lf = data.replace(b"\r\n", b"\n")
    canonical_crlf = canonical_lf.replace(b"\n", b"\r\n")
    lf_sha256 = hashlib.sha256(canonical_lf).hexdigest()
    crlf_sha256 = hashlib.sha256(canonical_crlf).hexdigest()
    if expected_sha256 not in {lf_sha256, crlf_sha256}:
        raise ValueError("official GARL visual_lhr config content differs")
    return {
        "raw_sha256": raw_sha256,
        "canonical_lf_sha256": lf_sha256,
        "canonical_crlf_sha256": crlf_sha256,
        "expected_sha256": expected_sha256,
        "raw_match": raw_sha256 == expected_sha256,
        "line_ending_normalized_match": raw_sha256 != expected_sha256,
    }


def _git_blob(release_root: Path, relative_path: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={release_root.resolve().as_posix()}",
            "-C",
            str(release_root),
            "rev-parse",
            f"HEAD:{relative_path}",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def load_verified_shard(
    shard_path: Path, receipt_path: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify sealed shard zero and expose its first real B128 without a global manifest."""

    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    rows = int(receipt.get("rows", -1))
    if (
        receipt.get("status") != "COMPLETE"
        or int(receipt.get("index", -1)) != 0
        or int(receipt.get("start", -1)) != 0
        or int(receipt.get("stop", -1)) != rows
        or rows < 128
        or Path(str(receipt.get("path", ""))).name != shard_path.name
        or int(receipt.get("bytes", -1)) != shard_path.stat().st_size
        or receipt.get("sha256") != _sha256(shard_path)
    ):
        raise ValueError("sealed shard-00000 receipt or bytes differ")
    with np.load(shard_path, allow_pickle=False) as stored:
        if set(stored.files) != REQUIRED_ARRAYS:
            raise ValueError("sealed shard-00000 array schema differs")
        arrays = {name: np.asarray(stored[name]) for name in stored.files}
    if any(value.shape[0] != rows for value in arrays.values()):
        raise ValueError("sealed shard-00000 row count differs")
    tokens = arrays["sample_token"].astype(str).tolist()
    if receipt.get("tokens_sha256") != _canonical_sha256(tokens):
        raise ValueError("sealed shard-00000 token digest differs")
    batch = {
        "rgb": torch.from_numpy(arrays["rgb_f16"][:128].astype(np.float32)),
        "ttc": torch.from_numpy(arrays["ttc_s"][:128].astype(np.float32)),
        "visible_height": torch.from_numpy(
            arrays["visible_height"][:128].astype(np.float32)
        ),
        "sample_token": tokens[:128],
    }
    validate_probe_batch(batch)
    return batch, receipt


def validate_probe_batch(batch: Mapping[str, Any]) -> None:
    """Require the exact full GARL visual-only training signature."""

    required = {"rgb", "ttc", "visible_height"}
    if not required.issubset(batch):
        raise ValueError(f"GARL graph probe batch lacks fields: {sorted(required - set(batch))}")
    rgb = batch["rgb"]
    target = batch["ttc"]
    visible = batch["visible_height"]
    if not all(isinstance(value, Tensor) for value in (rgb, target, visible)):
        raise TypeError("GARL graph probe fields must be tensors")
    if (
        tuple(rgb.shape) != (128, 2, 3, 128, 128)
        or tuple(target.shape) != (128,)
        or tuple(visible.shape) != (128, 2)
    ):
        raise ValueError("GARL graph probe requires exactly B128 real-cache inputs")


def compare_tensor_maps(
    reference: Mapping[str, Tensor],
    candidate: Mapping[str, Tensor],
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    """Compare named tensors using an explicit, serializable tolerance contract."""

    if atol < 0 or rtol < 0:
        raise ValueError("comparison tolerances must be non-negative")
    reference_keys = set(reference)
    candidate_keys = set(candidate)
    common = sorted(reference_keys & candidate_keys)
    missing = sorted(reference_keys - candidate_keys)
    unexpected = sorted(candidate_keys - reference_keys)
    maximum_absolute = 0.0
    maximum_relative = 0.0
    worst_tensor: str | None = None
    numeric_passed = True
    shape_mismatches: list[str] = []
    dtype_mismatches: list[str] = []
    for name in common:
        left = reference[name].detach().cpu()
        right = candidate[name].detach().cpu()
        if left.shape != right.shape:
            shape_mismatches.append(name)
            numeric_passed = False
            continue
        if left.dtype != right.dtype:
            dtype_mismatches.append(name)
            numeric_passed = False
        left64 = left.to(torch.float64)
        right64 = right.to(torch.float64)
        absolute = (left64 - right64).abs()
        local_absolute = float(absolute.max()) if absolute.numel() else 0.0
        denominator = left64.abs().clamp_min(torch.finfo(torch.float64).tiny)
        local_relative = float((absolute / denominator).max()) if absolute.numel() else 0.0
        if local_absolute >= maximum_absolute:
            maximum_absolute = local_absolute
            maximum_relative = local_relative
            worst_tensor = name
        if not torch.allclose(left64, right64, atol=atol, rtol=rtol, equal_nan=True):
            numeric_passed = False
    passed = not missing and not unexpected and not shape_mismatches and numeric_passed
    return {
        "passed": passed,
        "atol": atol,
        "rtol": rtol,
        "compared_tensors": len(common),
        "missing": missing,
        "unexpected": unexpected,
        "shape_mismatches": shape_mismatches,
        "dtype_mismatches": dtype_mismatches,
        "maximum_absolute": maximum_absolute,
        "maximum_relative_at_worst_absolute": maximum_relative,
        "worst_tensor": worst_tensor,
    }


def _clone_tensor_map(values: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {name: value.detach().cpu().clone() for name, value in values.items()}


def _gradients(model: nn.Module) -> dict[str, Tensor]:
    return {
        name: parameter.grad.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    }


def _optimizer_tensors(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> dict[str, Tensor]:
    names = {parameter: name for name, parameter in model.named_parameters()}
    result: dict[str, Tensor] = {}
    for parameter, state in optimizer.state.items():
        name = names[parameter]
        for key, value in state.items():
            if isinstance(value, Tensor):
                result[f"{name}.{key}"] = value.detach().cpu().clone()
    return result


def _forward_train(
    model: nn.Module, data: Tensor, target: Tensor, visible: Tensor
) -> tuple[Tensor, dict[str, Tensor], Tensor]:
    output, _, losses, _ = model.forward_train(  # type: ignore[attr-defined]
        data,
        target,
        visible_height_target=visible,
        mask_target=None,
        use_mask_supervison=[False] * len(target),
        epoch_idx=1,
    )
    selected = cast(dict[str, Tensor], losses)
    total = torch.stack(list(selected.values())).sum()
    return cast(Tensor, output), selected, total


def _restore_model(model: nn.Module, state: Mapping[str, Tensor]) -> None:
    model.load_state_dict(state, strict=True)
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.zero_()


def _assert_capture_contract(model: nn.Module) -> None:
    dropout = [
        name
        for name, item in model.named_modules()
        if isinstance(item, nn.modules.dropout._DropoutNd)
    ]
    if dropout:
        raise RuntimeError(f"GARL graph probe refuses stochastic dropout modules: {dropout}")
    if not any(isinstance(item, nn.modules.batchnorm._BatchNorm) for item in model.modules()):
        raise RuntimeError("GARL graph probe expected BatchNorm buffers to audit")


def _timed_eager(
    model: nn.Module,
    data: Tensor,
    target: Tensor,
    visible: Tensor,
    *,
    repeats: int,
) -> dict[str, float]:
    events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    started = time.perf_counter()
    for _ in range(repeats):
        model.zero_grad(set_to_none=True)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        _, _, total = _forward_train(model, data, target, visible)
        total.backward()
        end.record()
        events.append((begin, end))
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    values = [begin.elapsed_time(end) for begin, end in events]
    return {
        "cuda_mean_ms": sum(values) / len(values),
        "cuda_min_ms": min(values),
        "wall_total_s": wall,
        "wall_mean_ms": wall * 1000 / repeats,
    }


def _timed_graph(
    model: nn.Module,
    graph: torch.cuda.CUDAGraph,
    *,
    repeats: int,
) -> dict[str, float]:
    events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    started = time.perf_counter()
    for _ in range(repeats):
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.zero_()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        events.append((begin, end))
    torch.cuda.synchronize()
    wall = time.perf_counter() - started
    values = [begin.elapsed_time(end) for begin, end in events]
    return {
        "cuda_mean_ms": sum(values) / len(values),
        "cuda_min_ms": min(values),
        "wall_total_s": wall,
        "wall_mean_ms": wall * 1000 / repeats,
    }


def run_probe(
    *,
    release_root: Path,
    shard_path: Path,
    receipt_path: Path,
    expected_gpu_substring: str,
    seed: int,
    repeats: int,
    atol: float,
    rtol: float,
    cpu_preflight_only: bool = False,
) -> dict[str, Any]:
    """Run one disposable eager/graph parity step and descriptive timing probe."""

    if seed != 7 or repeats < 2 or repeats > 50:
        raise ValueError("probe requires seed 7 and repeats in [2,50]")
    if _release_head(release_root) != EXPECTED_RELEASE_COMMIT:
        raise ValueError("official GARL checkout commit differs")
    config_path = release_root / "configs/ablation/visual_lhr.yaml"
    config_identity = validate_config_bytes(config_path.read_bytes(), EXPECTED_CONFIG_SHA256)
    config_blob = _git_blob(release_root, "configs/ablation/visual_lhr.yaml")
    model_blob = _git_blob(release_root, "garl_ttc/models/ttc_network.py")
    if config_blob != EXPECTED_CONFIG_BLOB or model_blob != EXPECTED_MODEL_BLOB:
        raise ValueError("official GARL config/model Git blob differs")
    host_batch, shard_receipt = load_verified_shard(shard_path, receipt_path)

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["training_settings"]["batch_size"] = 128
    config["training_settings"]["num_threads"] = 0
    config["training_settings"]["total_epochs"] = 1
    sys.path.insert(0, str(release_root))
    from garl_ttc.models import TTCNetwork  # type: ignore[reportMissingImports]

    if cpu_preflight_only:
        model = TTCNetwork(config, is_train=True).float().cpu().train()
        _assert_capture_contract(model)
        optimizer_config = config["optimizer"]
        if optimizer_config["optim_type"] != "adam":
            raise ValueError("GARL CPU preflight expected official Adam")
        optimizer = torch.optim.Adam(
            [value for value in model.parameters() if value.requires_grad],
            lr=float(optimizer_config["lr"]),
            weight_decay=float(optimizer_config["weight_decay"]),
        )
        small_data = cast(Tensor, host_batch["rgb"][:2]).reshape(2, 6, 128, 128)
        small_target = cast(Tensor, host_batch["ttc"][:2])
        small_visible = cast(Tensor, host_batch["visible_height"][:2])
        with torch.no_grad():
            output, losses, total = _forward_train(
                model, small_data, small_target, small_visible
            )
        if not bool(torch.isfinite(total)):
            raise FloatingPointError("GARL CPU preflight objective is nonfinite")
        return {
            "schema": SCHEMA,
            "status": "CPU_PREFLIGHT_PASS",
            "executed_utc": datetime.now(UTC).isoformat(),
            "scientific_optimizer_steps": 0,
            "technical_optimizer_steps": 0,
            "checkpoint_written": False,
            "release_commit": EXPECTED_RELEASE_COMMIT,
            "release_config": config_identity,
            "release_config_git_blob": config_blob,
            "release_model_git_blob": model_blob,
            "shard_sha256": _sha256(shard_path),
            "shard_receipt_sha256": _sha256(receipt_path),
            "shard_receipt_tokens_sha256": shard_receipt["tokens_sha256"],
            "full_batch_shapes": {
                name: list(cast(Tensor, host_batch[name]).shape)
                for name in ("rgb", "ttc", "visible_height")
            },
            "model_parameter_count": sum(value.numel() for value in model.parameters()),
            "batchnorm_modules": sum(
                isinstance(value, nn.modules.batchnorm._BatchNorm)
                for value in model.modules()
            ),
            "dropout_modules": sum(
                isinstance(value, nn.modules.dropout._DropoutNd)
                for value in model.modules()
            ),
            "optimizer": type(optimizer).__name__,
            "optimizer_lr": optimizer.param_groups[0]["lr"],
            "optimizer_weight_decay": optimizer.param_groups[0]["weight_decay"],
            "smoke_rows": 2,
            "smoke_output_shape": list(output.shape),
            "smoke_loss_keys": list(losses),
            "smoke_total": float(total),
        }

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("GARL graph probe requires one allocated CUDA device")
    gpu_name = torch.cuda.get_device_name(0)
    if expected_gpu_substring.lower() not in gpu_name.lower():
        raise RuntimeError(f"expected GPU containing {expected_gpu_substring!r}, got {gpu_name!r}")
    from garl_ttc.engine.trainer import prepare_optimizer  # type: ignore[reportMissingImports]

    device = torch.device("cuda:0")
    data = cast(Tensor, host_batch["rgb"]).to(device, non_blocking=True).reshape(128, 6, 128, 128)
    target = cast(Tensor, host_batch["ttc"]).to(device, non_blocking=True)
    visible = cast(Tensor, host_batch["visible_height"]).to(device, non_blocking=True)
    torch.cuda.synchronize()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    eager_model = TTCNetwork(config, is_train=True).to(device).train()
    initial = _clone_tensor_map(eager_model.state_dict())
    graph_model = TTCNetwork(config, is_train=True).to(device).train()
    graph_model.load_state_dict(initial, strict=True)
    _assert_capture_contract(eager_model)
    _assert_capture_contract(graph_model)
    eager_optimizer, _ = prepare_optimizer(eager_model, config)
    graph_optimizer, _ = prepare_optimizer(graph_model, config)

    eager_optimizer.zero_grad(set_to_none=True)
    eager_output, eager_losses, eager_total = _forward_train(eager_model, data, target, visible)
    eager_total.backward()
    eager_gradients = _gradients(eager_model)
    eager_optimizer.step()
    eager_state = _clone_tensor_map(eager_model.state_dict())
    eager_optimizer_state = _optimizer_tensors(eager_model, eager_optimizer)

    # Warm up allocations on a side stream, then restore every model/BN buffer.
    warm_stream = torch.cuda.Stream()
    warm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm_stream):
        graph_optimizer.zero_grad(set_to_none=True)
        _, _, warm_total = _forward_train(graph_model, data, target, visible)
        warm_total.backward()
    torch.cuda.current_stream().wait_stream(warm_stream)
    torch.cuda.synchronize()
    _restore_model(graph_model, initial)

    graph_optimizer.zero_grad(set_to_none=True)
    graph = torch.cuda.CUDAGraph()
    capture_started = time.perf_counter()
    with torch.cuda.graph(graph):
        graph_output, graph_losses, graph_total = _forward_train(
            graph_model, data, target, visible
        )
        graph_total.backward()
    torch.cuda.synchronize()
    capture_wall = time.perf_counter() - capture_started

    # Capture itself ran BatchNorm and backward.  Rewind state but retain the
    # graph-owned gradient buffers, then perform exactly one parity replay.
    _restore_model(graph_model, initial)
    graph.replay()
    torch.cuda.synchronize()
    graph_gradients = _gradients(graph_model)
    graph_optimizer.step()
    graph_state = _clone_tensor_map(graph_model.state_dict())
    graph_optimizer_state = _optimizer_tensors(graph_model, graph_optimizer)

    comparisons = {
        "output": compare_tensor_maps(
            {"regression": eager_output}, {"regression": graph_output}, atol=atol, rtol=rtol
        ),
        "losses": compare_tensor_maps(eager_losses, graph_losses, atol=atol, rtol=rtol),
        "gradients": compare_tensor_maps(
            eager_gradients, graph_gradients, atol=atol, rtol=rtol
        ),
        "model_parameters_and_buffers_after_adam": compare_tensor_maps(
            eager_state, graph_state, atol=atol, rtol=rtol
        ),
        "optimizer_state_after_adam": compare_tensor_maps(
            eager_optimizer_state, graph_optimizer_state, atol=atol, rtol=rtol
        ),
    }
    parity_passed = all(value["passed"] for value in comparisons.values())

    # Timing is descriptive and excludes H2D/capture.  Both arms start from the
    # same post-step weights; optimizer steps are not timed or graphed.
    timing_state = _clone_tensor_map(eager_model.state_dict())
    eager_model.load_state_dict(timing_state, strict=True)
    graph_model.load_state_dict(timing_state, strict=True)
    eager_timing = _timed_eager(eager_model, data, target, visible, repeats=repeats)
    graph_timing = _timed_graph(graph_model, graph, repeats=repeats)
    return {
        "schema": SCHEMA,
        "status": "PASS" if parity_passed else "FAIL_PARITY",
        "executed_utc": datetime.now(UTC).isoformat(),
        "technical_optimizer_steps": 2,
        "scientific_optimizer_steps": 0,
        "checkpoint_written": False,
        "seed": seed,
        "batch_size": 128,
        "sample_tokens": list(map(str, host_batch["sample_token"])),
        "sample_token_count": len(host_batch["sample_token"]),
        "release_commit": EXPECTED_RELEASE_COMMIT,
        "release_config": config_identity,
        "release_config_git_blob": config_blob,
        "release_model_git_blob": model_blob,
        "shard_path": shard_path.name,
        "shard_sha256": _sha256(shard_path),
        "shard_receipt_sha256": _sha256(receipt_path),
        "shard_receipt_tokens_sha256": shard_receipt["tokens_sha256"],
        "source_rows_used": [0, 128],
        "gpu_name": gpu_name,
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "capture": {
            "scope": "forward_backward_only",
            "adam_inside_graph": False,
            "batchnorm_restored_after_warmup_and_capture": True,
            "capture_wall_s": capture_wall,
        },
        "tolerance": {"atol": atol, "rtol": rtol, "equal_nan": True},
        "comparisons": comparisons,
        "parity_passed": parity_passed,
        "timing": {
            "scope": "resident_B128_forward_backward_only",
            "repeats": repeats,
            "order": ["eager", "cuda_graph"],
            "eager": eager_timing,
            "cuda_graph": graph_timing,
            "descriptive_cuda_speedup": (
                eager_timing["cuda_mean_ms"] / graph_timing["cuda_mean_ms"]
            ),
            "descriptive_wall_speedup": (
                eager_timing["wall_mean_ms"] / graph_timing["wall_mean_ms"]
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--shard-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-gpu", default="4090")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--atol", type=float, default=1.0e-6)
    parser.add_argument("--rtol", type=float, default=1.0e-5)
    parser.add_argument("--cpu-preflight-only", action="store_true")
    args = parser.parse_args()
    started = datetime.now(UTC).isoformat()
    try:
        result = run_probe(
            release_root=args.release_root.resolve(strict=True),
            shard_path=args.shard.resolve(strict=True),
            receipt_path=args.shard_receipt.resolve(strict=True),
            expected_gpu_substring=args.expected_gpu,
            seed=args.seed,
            repeats=args.repeats,
            atol=args.atol,
            rtol=args.rtol,
            cpu_preflight_only=args.cpu_preflight_only,
        )
    except Exception as error:
        result = {
            "schema": SCHEMA,
            "status": "CAPTURE_OR_PREFLIGHT_FAILED",
            "started_utc": started,
            "failed_utc": datetime.now(UTC).isoformat(),
            "scientific_optimizer_steps": 0,
            "checkpoint_written": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(args.output)}), flush=True)
    if result["status"] not in {"PASS", "CPU_PREFLIGHT_PASS"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
