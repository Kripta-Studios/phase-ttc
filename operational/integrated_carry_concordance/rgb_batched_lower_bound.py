"""Measure real 32-ROI batched A5+C2F+PAIR latency with frozen OOF weights."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np
import pandas as pd
import torch

from e_jepa_ttc.data.stage61_pair_feature_cache import PairFeatureBatch
from e_jepa_ttc.rgb_port.contracts import RGB_SIZE
from e_jepa_ttc.rgb_port.data import TarFrameReader, crop_uint8, square_from_current_box
from e_jepa_ttc.rgb_port.features import pair133
from operational.dev32_outer.dev32_history import _sha256
from operational.integrated_carry_concordance.live_emitter import _fold_map, _models
from operational.rgb_port.train_producers import producer_features

ROOT = Path(__file__).resolve().parents[2]


def _percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, np.float64), q))


def _summary(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    values = [float(row[field]) for row in rows]
    return {
        "p50": float(statistics.median(values)),
        "p95": _percentile(values, 95),
        "maximum": max(values),
    }


def _source_batches(
    *, timing: Path, tokens: Path, panel: Path, eap_root: Path
) -> dict[int, dict[str, Any]]:
    emissions = json.loads(timing.read_text(encoding="utf-8"))["emissions"][
        "carry_previous"
    ]
    frozen = json.loads(tokens.read_text(encoding="utf-8"))
    folds = _fold_map(panel)
    index = pd.read_parquet(
        eap_root / "data/train.parquet",
        columns=[
            "sample_token",
            "sequence_id",
            "rgb_shard_path",
            "rgb_member_path",
            "rgb_exposure_start_timestamp_us",
            "rgb_exposure_end_timestamp_us",
        ],
        filters=[("sequence_id", "in", list(frozen["sequence_ids"]))],
    )
    by_token = {str(row.sample_token): row for row in index.itertuples(index=False)}
    predecessor: dict[str, tuple[Any, Any]] = {}
    for _, sequence_rows in index.groupby(index.sequence_id.astype(str)):
        records = list(
            sequence_rows.sort_values("rgb_exposure_end_timestamp_us").itertuples(index=False)
        )
        for older, prior, current in zip(records[:-2], records[1:-1], records[2:], strict=True):
            if int(prior.rgb_exposure_end_timestamp_us) <= int(
                current.rgb_exposure_start_timestamp_us
            ) and int(older.rgb_exposure_end_timestamp_us) <= int(
                prior.rgb_exposure_start_timestamp_us
            ):
                predecessor[str(current.sample_token)] = older, prior
    token_lookup: dict[tuple[str, int], str] = {}
    offset = 0
    for sequence in frozen["sequence_ids"]:
        count = len(frozen["calendar"][sequence])
        sequence_tokens = frozen["sample_tokens"][offset : offset + count]
        offset += count
        for calendar_row, token in zip(
            frozen["calendar"][sequence], sequence_tokens, strict=True
        ):
            token_lookup[str(sequence), int(calendar_row[0])] = str(token)

    selected: dict[int, tuple[str, int, list[dict[str, Any]], Any, Any]] = {}
    for sequence, ticks in emissions.items():
        fold = folds[str(sequence)]
        if fold in selected:
            continue
        for query_text, rows in ticks.items():
            if len(rows) != 32:
                continue
            token = token_lookup[str(sequence), int(query_text)]
            if token not in predecessor or token not in by_token:
                continue
            older, prior = predecessor[token]
            selected[fold] = str(sequence), int(query_text), rows, older, prior
            break
    if set(selected) != set(range(5)):
        missing = sorted(set(range(5)) - set(selected))
        raise ValueError(f"real 32-ROI source batch missing folds: {missing}")

    reader = TarFrameReader(eap_root, max_open=8)
    result: dict[int, dict[str, Any]] = {}
    try:
        for fold, (sequence, query, rows, older, prior) in selected.items():
            previous = reader.read_uint8(
                str(older.rgb_shard_path), str(older.rgb_member_path)
            )
            current = reader.read_uint8(
                str(prior.rgb_shard_path), str(prior.rgb_member_path)
            )
            boxes = [list(map(float, row["box"])) for row in rows]
            crops = np.stack(
                [
                    np.stack(
                        (
                            crop_uint8(previous, square_from_current_box(box)),
                            crop_uint8(current, square_from_current_box(box)),
                        )
                    )
                    for box in boxes
                ]
            )
            if crops.shape != (32, 2, 3, RGB_SIZE, RGB_SIZE):
                raise ValueError(f"unexpected crop batch: {crops.shape}")
            delta = np.full(
                (32, 1),
                max(
                    1,
                    int(prior.rgb_exposure_end_timestamp_us)
                    - int(older.rgb_exposure_end_timestamp_us),
                )
                / 1e6,
                np.float32,
            )
            result[fold] = {
                "sequence_id": sequence,
                "query_us": query,
                "boxes": boxes,
                "previous": previous,
                "current": current,
                "images": np.ascontiguousarray(crops.astype(np.float32) / np.float32(255.0)),
                "delta": delta,
            }
    finally:
        reader.close()
    return result


def _crop_batch(source: dict[str, Any]) -> np.ndarray:
    previous, current = source["previous"], source["current"]
    return np.ascontiguousarray(
        np.stack(
            [
                np.stack(
                    (
                        crop_uint8(previous, square_from_current_box(box)),
                        crop_uint8(current, square_from_current_box(box)),
                    )
                )
                for box in source["boxes"]
            ]
        ).astype(np.float32)
        / np.float32(255.0)
    )


def _infer(
    producers: dict[str, torch.nn.Module],
    pair: torch.nn.Module,
    images_np: np.ndarray,
    delta_np: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    images = torch.from_numpy(images_np).to(device)
    deltas = torch.from_numpy(delta_np).to(device)
    with torch.inference_mode():
        outputs = {
            name: producer_features(model, images, deltas)
            for name, model in producers.items()
        }
    a5 = outputs["R_A5"]
    support = a5["support"]
    pair_x = pair133(
        a5["token128"],
        deltas[:, -1],
        torch.stack(
            (support[:, -1], torch.minimum(support[:, -2], support[:, -1])), -1
        ),
    ).cpu()
    with torch.inference_mode():
        return pair(PairFeatureBatch(pair_x))


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available() or args.device.type != "cuda":
        raise RuntimeError("this synchronized benchmark requires CUDA")
    if args.replicates != 1 or args.measured_per_fold != 4:
        raise ValueError(
            "bounded diagnostic requires 1 replicate and 4 timed iterations "
            "per source tick/fold"
        )
    sources = _source_batches(
        timing=args.timing,
        tokens=args.tokens,
        panel=args.panel,
        eap_root=args.eap_root,
    )
    models = {}
    checkpoint_hashes = {}
    for fold in range(5):
        path = args.checkpoints / f"natural_concordance_fold{fold}_256/CHECKPOINT.pt"
        saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        producers, pair, _ = _models(saved, args.recipe, args.device)
        models[fold] = producers, pair
        checkpoint_hashes[str(fold)] = _sha256(path)

    raw: dict[str, list[dict[str, Any]]] = {}
    args.progress.parent.mkdir(parents=True, exist_ok=True)
    with args.progress.open("x", encoding="utf-8", buffering=1) as progress:
        for replicate, order in enumerate([list(range(5))]):
            rows: list[dict[str, Any]] = []
            for fold in order:
                source = sources[fold]
                producers, pair = models[fold]
                for _ in range(args.warmup):
                    _infer(producers, pair, source["images"], source["delta"], args.device)
                torch.cuda.synchronize()
                for iteration in range(args.measured_per_fold):
                    began = perf_counter_ns()
                    _infer(producers, pair, source["images"], source["delta"], args.device)
                    torch.cuda.synchronize()
                    tensor_to_pair_ms = (perf_counter_ns() - began) / 1e6
                    began = perf_counter_ns()
                    crops = _crop_batch(source)
                    crop_done = perf_counter_ns()
                    pair_phase = _infer(
                        producers, pair, crops, source["delta"], args.device
                    )
                    torch.cuda.synchronize()
                    row = {
                        "replicate": replicate,
                        "fold": fold,
                        "iteration": iteration,
                        "rois": 32,
                        "pair_rows": len(pair_phase),
                        "crop_ms": (crop_done - began) / 1e6,
                        "tensor_ram_to_pair_ms": tensor_to_pair_ms,
                        "frames_ram_to_pair_ms": (perf_counter_ns() - began) / 1e6,
                    }
                    rows.append(row)
                    progress.write(json.dumps(row, allow_nan=False) + "\n")
                    progress.flush()
                    os.fsync(progress.fileno())
                    print(json.dumps(row), flush=True)
            raw[str(replicate)] = rows
    return {
        "schema": "phase_ttc_integrated_rgb_batched_lower_bound_v1",
        "status": "measured_stage_only_not_end_to_end",
        "scope": (
            "32 real carried-box ROI crops plus one batched A5, C2F and CPU PAIR call; "
            "excludes event detector, selection, tracker, GEO_LEARNED, context, heads and JSON"
        ),
        "batch_shape": [32, 2, 3, RGB_SIZE, RGB_SIZE],
        "population": {
            "replicates": args.replicates,
            "folds": 5,
            "unique_source_ticks_per_replicate": 5,
            "timed_iterations_per_source_tick": args.measured_per_fold,
            "timed_calls_per_replicate": 5 * args.measured_per_fold,
            "rois_per_tick": 32,
        },
        "summary": {
            replicate: {
                field: _summary(rows, field)
                for field in (
                    "crop_ms",
                    "tensor_ram_to_pair_ms",
                    "frames_ram_to_pair_ms",
                )
            }
            for replicate, rows in raw.items()
        },
        "raw": raw,
        "inputs": {
            "timing_sha256": _sha256(args.timing),
            "tokens_sha256": _sha256(args.tokens),
            "panel_sha256": _sha256(args.panel),
            "recipe_sha256": _sha256(args.recipe),
            "checkpoint_sha256_by_fold": checkpoint_hashes,
            "runner_sha256": _sha256(Path(__file__)),
            "progress_path": str(args.progress.resolve()),
            "progress_sha256": _sha256(args.progress),
        },
        "environment": {
            "host": platform.node(),
            "os": platform.platform(),
            "python": sys.version,
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "gpu": torch.cuda.get_device_name(),
            "cpu_threads": torch.get_num_threads(),
            "wall_clock": "time.perf_counter_ns with torch.cuda.synchronize before/after",
        },
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--eap-root", type=Path, default=Path(r"E:\eAP_dataset"))
    result.add_argument(
        "--timing",
        type=Path,
        default=ROOT / "docs/sota_20261121/event_detector_memory/TIMING_MEASUREMENT.json",
    )
    result.add_argument(
        "--tokens",
        type=Path,
        default=ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json",
    )
    result.add_argument(
        "--panel",
        type=Path,
        default=ROOT / "docs/sota_20261121/dev32_outer/natural_concordance/PANEL/PANEL.json",
    )
    result.add_argument(
        "--recipe", type=Path, default=ROOT / "configs/rgb_port/producers.json"
    )
    result.add_argument("--checkpoints", type=Path, default=ROOT / "artifacts/dev32_outer")
    result.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    result.add_argument("--warmup", type=int, default=8)
    result.add_argument("--replicates", type=int, default=1)
    result.add_argument("--measured-per-fold", type=int, default=4)
    result.add_argument(
        "--progress",
        type=Path,
        default=ROOT
        / "docs/sota_20261121/integrated_carry_concordance/"
        "RGB_BATCHED_LOWER_BOUND.progress.jsonl",
    )
    result.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "docs/sota_20261121/integrated_carry_concordance/RGB_BATCHED_LOWER_BOUND.json",
    )
    return result


def main() -> int:
    args = parser().parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "summary": report["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
