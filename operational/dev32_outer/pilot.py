"""Run one real, freshly initialized R_A5 update on an isolated dev32 role.

This pilot deliberately reads only TRAIN40 metadata/targets and raw RGB.  It
does not consume historical learned features, checkpoints or predictions.  A
fresh DINOv3 teacher pass supplies the frozen relational target and a fresh
R_A5 instance performs one authentic optimizer update.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn import functional

from e_jepa_ttc.data.object_event_v4 import ObjectEventV4Batch
from e_jepa_ttc.distillation.dinov3_relational import local_cosine_relation_maps
from e_jepa_ttc.losses.causal_scale_ttc import CausalScaleTTCLossConfig
from e_jepa_ttc.rgb_port.data import TarFrameReader, decode_query
from e_jepa_ttc.training.causal_scale_eap import _autocast, _foreground_only_loss_config
from operational.independent_refit.fitter import state_tensor_sha256
from operational.rgb_port.recipe import resolved_recipe
from operational.rgb_port.train_producers import _producer_loss, _validate_batch, build_producer

EXPECTED_DINO_REVISION = "e959efa74c867491dcfe3ec3e4f97382e39025b3"


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _folds(protocol: dict[str, Any]) -> dict[int, set[str]]:
    return {
        fold: set(map(str, protocol["outer_design"][f"fold_{fold}"]))
        for fold in range(int(protocol["outer_design"]["folds"]))
    }


def _read_role_rows(paths: list[Path], sequences: set[str]) -> pd.DataFrame:
    columns = [
        "sample_token", "sequence_id", "track_id", "producer_frame_count",
        "producer_times_us", "producer_sensor_times_us", "producer_shards",
        "producer_members", "producer_boxes_xyxy", "roi_xyxy", "target_ttc",
    ]
    if not sequences:
        raise ValueError("role must specify at least one sequence")
    filters = [("sequence_id", "in", sorted(sequences))]
    pieces = [pd.read_parquet(path, columns=columns, filters=filters) for path in paths]
    frame = pd.concat(pieces, ignore_index=True)
    if (
        frame["sample_token"].duplicated().any()
        or set(frame["sequence_id"].astype(str)) != sequences
    ):
        raise ValueError("role rows do not cover the isolated sequence set exactly")
    return frame


def _select_pilot_rows(frame: pd.DataFrame, *, count: int, new_sequences: set[str]) -> pd.DataFrame:
    # Prefer the sequences absent from historical outer0/inner1 P, proving this
    # run is not merely replaying that prepared P population.
    candidates = frame.loc[
        frame["sequence_id"].astype(str).isin(new_sequences)
        & (frame["producer_frame_count"].astype(int) == 2)
    ].sort_values(["sequence_id", "sample_token"], kind="stable")
    chosen = candidates.groupby("sequence_id", sort=True).head(1).head(count)
    if len(chosen) < count:
        extra = candidates.loc[~candidates.index.isin(chosen.index)].head(count - len(chosen))
        chosen = pd.concat([chosen, extra])
    if len(chosen) != count:
        raise ValueError("not enough genuine T2 rows for the requested pilot")
    return chosen.reset_index(drop=True)


def _dino_relations(
    rgb: torch.Tensor, model_path: Path, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    from transformers import AutoImageProcessor, AutoModel

    started = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    mean = torch.tensor(processor.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, device=device).view(1, 3, 1, 1)
    endpoints = rgb[:, :2].reshape(-1, 3, 128, 128).to(device)
    endpoints = functional.interpolate(
        endpoints, size=(256, 256), mode="bilinear", align_corners=False
    )
    endpoints = (endpoints - mean) / std
    features_parts: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(endpoints), 8):
            output = model(endpoints[start : start + 8], output_hidden_states=True)
            hidden = list(output.hidden_states or [])
            candidates = [
                value
                for value in hidden
                if value.ndim == 4 and value.shape[-2:] == (32, 32)
            ]
            if len(candidates) != 1:
                raise RuntimeError(
                    f"expected one DINO 32x32 hidden state, found {len(candidates)}"
                )
            features_parts.append(candidates[0])
    features_flat = torch.cat(features_parts)
    features = features_flat.reshape(rgb.shape[0], 2, features_flat.shape[1], 32, 32)
    relations = local_cosine_relation_maps(features)
    del model, output, hidden, candidates, features, features_flat, endpoints
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return relations.values.cpu(), relations.valid.cpu(), {
        "wall_seconds": time.perf_counter() - started,
        "model_path": str(model_path),
        "revision": model_path.name,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the bounded real-data pilot and return its auditable receipt."""
    process_started = time.perf_counter()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    blocks = _folds(protocol)
    partition = json.loads(args.partition.read_text(encoding="utf-8"))
    development = set(map(str, partition["development_sequence_ids"]))
    sealed = set(map(str, partition["sealed_sequence_ids"]))
    if len(development) != 32 or len(sealed) != 8 or development & sealed:
        raise ValueError("expected exact disjoint dev32/sealed8 partition")
    if development | sealed != set().union(*blocks.values()):
        raise ValueError("partition does not cover the matched-outer TRAIN40 universe")
    outer, inner = int(args.outer_fold), int(args.inner_fold)
    if outer == inner:
        raise ValueError("outer and inner folds must differ")
    outer_sequences = blocks[outer] & development
    inner_sequences = blocks[inner] & development
    train_sequences = development - outer_sequences - inner_sequences
    excluded_sequences = outer_sequences | inner_sequences | sealed
    if (
        train_sequences & excluded_sequences
        or train_sequences | outer_sequences | inner_sequences != development
    ):
        raise ValueError("nested dev32 role isolation differs")
    historical_p = set().union(*(blocks[index] for index in (2, 3, 4)))
    newly_admitted = train_sequences - historical_p
    if not newly_admitted:
        raise ValueError("pilot must exercise a sequence absent from historical P")

    metadata_started = time.perf_counter()
    role_rows = _read_role_rows(args.role_rows, train_sequences)
    chosen = _select_pilot_rows(role_rows, count=int(args.rows), new_sequences=newly_admitted)
    metadata_seconds = time.perf_counter() - metadata_started
    if set(chosen["sequence_id"].astype(str)) & excluded_sequences:
        raise RuntimeError("excluded sequence entered pilot rows")

    decode_started = time.perf_counter()
    reader = TarFrameReader(args.eap_root, max_open=4)
    try:
        samples = [
            decode_query(row, eap_root=args.eap_root, reader=reader)
            for row in chosen.to_dict("records")
        ]
    finally:
        reader.close()
    decode_seconds = time.perf_counter() - decode_started
    rgb = torch.from_numpy(np.stack([sample["rgb"] for sample in samples])).float()
    if rgb.shape != (len(chosen), 2, 3, 128, 128):
        raise ValueError(f"unexpected real RGB pilot shape: {tuple(rgb.shape)}")
    dino_values, dino_valid, dino_receipt = _dino_relations(rgb, args.dino_model, args.device)

    batch = ObjectEventV4Batch(
        events=rgb,
        delta_t_s=torch.from_numpy(np.stack([sample["delta_t_s"] for sample in samples])).float(),
        observable_motion=torch.empty((len(samples), 0), dtype=torch.float32),
        visible_heights_px=torch.from_numpy(
            np.stack([sample["visible_heights_px"] for sample in samples])
        ).float(),
        target_ttc_s=torch.from_numpy(chosen["target_ttc"].to_numpy(np.float32)),
        boxes_xyxy=torch.from_numpy(
            np.stack([sample["boxes_in_crop_xyxy"] for sample in samples])
        ).float(),
        common_square_xyxy=torch.from_numpy(
            np.stack([sample["roi_xyxy"] for sample in samples])
        ).float(),
        sequence_ids=chosen["sequence_id"].astype(str).tolist(),
        sample_tokens=chosen["sample_token"].astype(str).tolist(),
        track_ids=chosen["track_id"].astype(str).tolist(),
        dinov3_relation_targets=dino_values.float(),
        dinov3_relation_valid=dino_valid,
    )
    source_identity = hashlib.sha256(
        "\n".join(batch.sample_tokens).encode("utf-8")
    ).hexdigest()
    recipe = resolved_recipe(
        args.recipe,
        fit_id="R_A5",
        producer_population=len(samples),
        role_manifest_sha256=source_identity,
        microbatch_size=len(samples),
    )
    torch.manual_seed(recipe.seed)
    torch.cuda.manual_seed_all(recipe.seed)
    model = build_producer(recipe).to(args.device).train()
    initial_state = state_tensor_sha256(model.state_dict())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(recipe.training_config["learning_rate"]),
        weight_decay=float(recipe.training_config["weight_decay"]),
    )
    loss_config = _foreground_only_loss_config(CausalScaleTTCLossConfig(**recipe.loss_config))
    training_started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    device_batch = batch.to(args.device)
    _validate_batch(device_batch, recipe)
    with _autocast(args.device, str(recipe.training_config["precision"])):
        total, components = _producer_loss(model, device_batch, loss_config)
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if args.device.type == "cuda":
        torch.cuda.synchronize(args.device)
    training_seconds = time.perf_counter() - training_started
    final_state = state_tensor_sha256(model.state_dict())
    if final_state == initial_state:
        raise RuntimeError("authentic R_A5 update did not change model state")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output_dir / "R_A5_PILOT.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        checkpoint,
    )
    result: dict[str, Any] = {
        "schema": "phase_ttc_dev32_outer_real_r_a5_pilot_v1",
        "status": "COMPLETE_ONE_AUTHENTIC_UPDATE",
        "scientific_scope": "cost_and_pipeline_pilot_only_no_precision_or_selection",
        "partition": {
            "outer_fold": outer,
            "inner_fold": inner,
            "train_sequences": sorted(train_sequences),
            "excluded_sequences": sorted(excluded_sequences),
            "new_vs_historical_p_sequences": sorted(newly_admitted),
            "pilot_sequences": sorted(set(batch.sequence_ids)),
            "test_rows_opened": 0,
        },
        "inputs": {
            "rows": len(samples),
            "tokens": batch.sample_tokens,
            "real_rgb_shape": list(rgb.shape),
            "historical_learned_features_read": 0,
            "historical_checkpoints_loaded": 0,
            "historical_predictions_read": 0,
            "dino_targets_freshly_generated": True,
        },
        "timing_seconds": {
            "metadata_and_selection": metadata_seconds,
            "raw_rgb_decode": decode_seconds,
            "fresh_dino": dino_receipt["wall_seconds"],
            "r_a5_update": training_seconds,
            "process": time.perf_counter() - process_started,
        },
        "training": {
            "fit_id": "R_A5", "seed": recipe.seed, "updates": 1,
            "loss": float(total.detach().float().cpu()),
            "components": {
                key: float(value.detach().float().cpu())
                for key, value in components.items()
            },
            "initial_model_state_sha256": initial_state,
            "final_model_state_sha256": final_state,
            "checkpoint_sha256": sha256(checkpoint),
            "checkpoint_bytes": checkpoint.stat().st_size,
        },
        "teacher": dino_receipt,
        "sources": {
            "protocol_sha256": sha256(args.protocol),
            "query_index_sha256": sha256(args.query_index),
            "role_rows_sha256": {str(path): sha256(path) for path in args.role_rows},
            "recipe_sha256": sha256(args.recipe),
        },
        "runtime": {
            "time": datetime.now(UTC).isoformat(), "platform": platform.platform(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "device": str(args.device),
            "gpu": torch.cuda.get_device_name(args.device) if args.device.type == "cuda" else None,
            "peak_cuda_bytes": (
                int(torch.cuda.max_memory_allocated(args.device))
                if args.device.type == "cuda"
                else 0
            ),
        },
    }
    receipt = args.output_dir / "RECEIPT.json"
    receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--protocol", type=Path, required=True)
    result.add_argument("--partition", type=Path, required=True)
    result.add_argument("--query-index", type=Path, required=True)
    result.add_argument("--role-rows", type=Path, action="append", required=True)
    result.add_argument("--eap-root", type=Path, required=True)
    result.add_argument("--dino-model", type=Path, required=True)
    result.add_argument("--recipe", type=Path, required=True)
    result.add_argument("--output-dir", type=Path, required=True)
    result.add_argument("--outer-fold", type=int, default=0)
    result.add_argument("--inner-fold", type=int, default=2)
    result.add_argument("--rows", type=int, default=2, choices=range(1, 33))
    result.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    return result


def main() -> int:
    args = parser().parse_args()
    value = run(args)
    print(
        json.dumps(
            {"status": value["status"], "timing_seconds": value["timing_seconds"]},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
