"""Run the preregistered focused GEO_LEARNED OOF box-scale experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from operational.phase_geometry.geometry import compute_table, learned_inputs
from operational.phase_geometry.heads import predict_head
from operational.phase_geometry.metrics import (
    band_index,
    bootstrap_overall,
    json_safe,
    row_mid,
    summarize,
)
from operational.phase_geometry.variants import VARIANTS, design

from .perturb import box_iou, perturb_histories

SEED = 20261128
HEAD_SEED = 7
BOOTSTRAPS = 10_000
THRESHOLD = 93.7
CONDITIONS = (
    ("constant_track", 0.5),
    ("constant_track", 0.7),
    ("control", 1.0),
    ("constant_track", 1.5),
    ("constant_track", 2.0),
    ("constant_track", 3.0),
    ("independent_frame", 0.02),
    ("independent_frame", 0.05),
    ("independent_frame", 0.10),
    ("independent_frame", 0.20),
)


def sha256(path: Path) -> str:
    """SHA-256 of one file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cluster_mean_ci(
    values: NDArray[Any], groups: NDArray[Any], *, seed: int = SEED
) -> dict[str, float | int]:
    """Pooled-row mean and sequence-cluster bootstrap percentile interval."""
    x = np.asarray(values, dtype=np.float64)
    names, inverse = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    sums = np.bincount(inverse, weights=x, minlength=len(names))
    counts = np.bincount(inverse, minlength=len(names))
    draws = np.random.default_rng(seed).integers(0, len(names), (BOOTSTRAPS, len(names)))
    distribution = sums[draws].sum(1) / counts[draws].sum(1)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return {
        "point": float(x.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "clusters": len(names),
        "replicates": BOOTSTRAPS,
    }


def _load_npz(path: Path) -> dict[str, NDArray[Any]]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def validate_histories(
    row_times: NDArray[Any], frame_times: list[NDArray[Any]], box_histories: list[NDArray[Any]]
) -> None:
    """Reject empty, non-monotonic, future-bearing or misaligned box histories."""
    if not (len(row_times) == len(frame_times) == len(box_histories)):
        raise ValueError("row and history collections are misaligned")
    for index, (query, times, boxes) in enumerate(
        zip(row_times, frame_times, box_histories, strict=True)
    ):
        t = np.asarray(times, dtype=np.int64).reshape(-1)
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        if len(t) == 0:
            raise ValueError(f"row {index} has an empty box history")
        if len(t) != len(b):
            raise ValueError(f"row {index} has misaligned frame/box history")
        if np.any(np.diff(t) < 0):
            raise ValueError(f"row {index} has non-monotonic frame timestamps")
        if int(t[-1]) > int(query):
            raise ValueError(f"row {index} contains a frame later than the query")


def load_oof_heads(
    arrays: dict[str, NDArray[Any]],
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Load five frozen seed-7 heads and audit their colocated sealed OOF predictions."""
    import torch

    torch.set_num_threads(2)
    states: dict[int, dict[str, Any]] = {}
    historical_diffs: list[float] = []
    weight_hashes: dict[str, str] = {}
    variant = VARIANTS["GEO_LEARNED"]
    for fold in range(5):
        fold_dir = Path("operational/matched_outer/run") / f"fold{fold}"
        path = fold_dir / "box_head_seed7.state.pt"
        if not path.is_file():
            raise FileNotFoundError(f"frozen OOF head is missing: {path}")
        eval_rows = np.flatnonzero(arrays["fold"] == fold)
        state = torch.load(path, map_location="cpu", weights_only=True)
        states[fold] = state
        weight_hashes[str(fold)] = sha256(path)
        x_eval, a_eval, w_eval = design(variant, arrays, eval_rows)
        current = predict_head(state, x_eval, a_eval, w_eval)["ttc"]
        historical = _load_npz(fold_dir / "box_head_seed7.npz")
        if not np.array_equal(historical["rows"], eval_rows):
            raise ValueError(f"historical OOF row order differs for fold {fold}")
        historical_diffs.append(float(np.max(np.abs(current - historical["ttc"]))))
    return states, {
        "source": "operational/matched_outer/run/fold*/box_head_seed7.state.pt",
        "weight_sha256_by_fold": weight_hashes,
        "max_abs_ttc_difference_seconds": max(historical_diffs),
        "refit_performed": False,
    }


def evaluate_condition(
    base: dict[str, NDArray[Any]],
    raw: NDArray[Any],
    iou: NDArray[Any],
    states: dict[int, dict[str, Any]],
    family: str,
    level: float,
) -> tuple[dict[str, Any], NDArray[np.float64]]:
    """Predict every row with its held-out-fold head and summarize one condition."""
    variant = VARIANTS["GEO_LEARNED"]
    arrays = dict(base)
    arrays["geometry_raw"] = np.asarray(raw)
    arrays["geometry_g"] = learned_inputs(raw)
    prediction = np.empty(len(raw), dtype=np.float64)
    for fold, state in states.items():
        rows = np.flatnonzero(base["fold"] == fold)
        x, anchor, width = design(variant, arrays, rows)
        prediction[rows] = predict_head(state, x, anchor, width)["ttc"]
    truth = base["target_ttc"]
    groups = base["group_id"]
    mids = row_mid(truth, prediction)
    bands = band_index(truth)
    absolute = np.abs(prediction - truth)
    relative = absolute / np.abs(truth)
    official = summarize(truth, prediction)
    result = {
        "family": family,
        "level": level,
        "rows": len(truth),
        "sequences": len(set(groups.tolist())),
        "overall": bootstrap_overall(mids, bands, groups, replicates=BOOTSTRAPS, seed=SEED),
        "official_metrics": official,
        "absolute_error_seconds": cluster_mean_ci(absolute, groups),
        "relative_absolute_error": cluster_mean_ci(relative, groups),
        "iou_current": {
            **cluster_mean_ci(np.asarray(iou), groups),
            "median": float(np.median(iou)),
        },
        "usable": bool(official["overall_MiD"] <= THRESHOLD),
        "failed_predictions": int((~np.isfinite(prediction) | (np.abs(prediction) < 0.1)).sum()),
    }
    return result, prediction


def main() -> None:
    """Execute data loading, OOF head fitting, perturbation and reporting inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument(
        "--geometry-work", type=Path, default=Path("artifacts/sota_20261118/geometry/work")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/sota_20261121/box_tolerance")
    )
    parser.add_argument(
        "--docs", type=Path, default=Path("docs/sota_20261121/box_tolerance")
    )
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    started = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    args.docs.mkdir(parents=True, exist_ok=True)
    base = _load_npz(args.geometry_work / "train_inputs.npz")
    columns = [
        "sample_token",
        "sequence_id",
        "track_id",
        "timestamp_us",
        "frame_timestamps_us",
        "boxes_xyxy",
    ]
    frame = pd.read_parquet(args.train_data, columns=columns)
    frame = frame.set_index("sample_token").loc[base["sample_token"].astype(str)].reset_index()
    if not np.array_equal(frame["sequence_id"].to_numpy(str), base["group_id"].astype(str)):
        raise ValueError("parquet sequence order differs from sealed geometry work file")
    sequences = frame["sequence_id"].astype(str).tolist()
    tracks = frame["track_id"].astype(str).tolist()
    row_times = frame["timestamp_us"].to_numpy(np.int64)
    histories_t = [np.asarray(value, dtype=np.int64) for value in frame["frame_timestamps_us"]]
    histories_b = [np.stack(value).astype(np.float64) for value in frame["boxes_xyxy"]]
    validate_histories(row_times, histories_t, histories_b)
    states, head_audit = load_oof_heads(base)
    rows: list[dict[str, Any]] = []
    predictions: dict[str, NDArray[np.float64]] = {}
    control_max_geometry_gap = 0.0
    for family, level in CONDITIONS:
        actual_family = "constant_track" if family == "control" else family
        actual_level = 1.0 if family == "control" else level
        boxes = perturb_histories(
            sequences,
            tracks,
            histories_t,
            histories_b,
            family=actual_family,
            level=actual_level,
            seed=SEED,
        )
        raw, disagreements = compute_table(sequences, tracks, row_times, histories_t, boxes)
        if disagreements:
            raise ValueError(f"perturbed physical frames disagree: {disagreements}")
        current_original = np.stack([b[-1] for b in histories_b])
        current_perturbed = np.stack([b[-1] for b in boxes])
        iou = box_iou(current_original, current_perturbed)
        if family == "control":
            control_max_geometry_gap = float(np.max(np.abs(raw - base["geometry_raw"])))
            if control_max_geometry_gap > 1e-12:
                raise ValueError("identity control did not reproduce sealed geometry")
        result, prediction = evaluate_condition(base, raw, iou, states, family, level)
        result["box_disagreements"] = disagreements
        rows.append(result)
        predictions[f"{family}_{level:g}"] = prediction
        print(
            json.dumps(
                {"family": family, "level": level, "overall": result["overall"]["point"]}
            ),
            flush=True,
        )
    protocol = args.docs / "PROTOCOL.md"
    result = {
        "schema": "wp6_box_tolerance_focused_v1",
        "scope": "GEO_LEARNED seed-7 OOF; constant track scale vs independent frame scale noise",
        "development_only": True,
        "private_test_read": False,
        "threshold_overall_mid": THRESHOLD,
        "protocol_sha256": sha256(protocol),
        "population": {"rows": len(base["target_ttc"]), "sequences": 40, "folds": 5},
        "seeds": {"head": HEAD_SEED, "perturbation": SEED, "bootstrap": SEED},
        "threads": {"omp": 2, "mkl": 2, "torch": 2},
        "head_reproduction_audit": head_audit,
        "control_max_geometry_abs_gap": control_max_geometry_gap,
        "conditions": rows,
        "inputs": {
            "train_data_sha256": sha256(args.train_data),
            "train_inputs_sha256": sha256(args.geometry_work / "train_inputs.npz"),
        },
        "elapsed_seconds": time.time() - started,
    }
    result_path = args.docs / "RESULTS.json"
    result_path.write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (args.docs / "CURVES.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "family", "level", "iou_mean", "iou_median", "overall_mid",
                "overall_ci95_low", "overall_ci95_high", "mae_seconds", "relative_error", "usable",
            ],
        )
        writer.writeheader()
        for item in rows:
            writer.writerow({
                "family": item["family"],
                "level": item["level"],
                "iou_mean": item["iou_current"]["point"],
                "iou_median": item["iou_current"]["median"],
                "overall_mid": item["overall"]["point"],
                "overall_ci95_low": item["overall"]["ci95_low"],
                "overall_ci95_high": item["overall"]["ci95_high"],
                "mae_seconds": item["absolute_error_seconds"]["point"],
                "relative_error": item["relative_absolute_error"]["point"],
                "usable": item["usable"],
            })
    np.savez_compressed(args.output / "predictions.npz", **predictions)
    (args.output / "RUN_RECEIPT.json").write_text(
        json.dumps(
            {
                "results_sha256": sha256(result_path),
                "curves_sha256": sha256(args.docs / "CURVES.csv"),
                "predictions_sha256": sha256(args.output / "predictions.npz"),
                "private_test_read": False,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
