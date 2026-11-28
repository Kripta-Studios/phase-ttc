"""Preregistered 32-sequence causal log-size smoothing follow-up."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from operational.phase_geometry.geometry import compute_table, learned_inputs
from operational.phase_geometry.heads import predict_head
from operational.phase_geometry.metrics import band_index, bootstrap_overall, json_safe, row_mid
from operational.phase_geometry.variants import VARIANTS, design

from .perturb import box_iou, perturb_histories, scale_box
from .run import SEED, cluster_mean_ci, sha256, validate_histories

ALPHA = 0.35
FOLDS = (0, 1, 2, 3, 4)


def causal_log_size_ema(
    sequence_ids: Sequence[str],
    track_ids: Sequence[str],
    frame_times: Sequence[Sequence[int] | NDArray[Any]],
    box_histories: Sequence[Sequence[Sequence[float]] | NDArray[Any]],
    *,
    alpha: float = ALPHA,
) -> list[NDArray[np.float64]]:
    """Apply one causal EMA state per physical track to log width and height."""
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    source: dict[tuple[str, str, int], NDArray[np.float64]] = {}
    track_frames: dict[tuple[str, str], set[int]] = {}
    for seq, track, times, boxes in zip(
        sequence_ids, track_ids, frame_times, box_histories, strict=True
    ):
        track_key = (str(seq), str(track))
        for timestamp, box in zip(times, boxes, strict=True):
            key = (*track_key, int(timestamp))
            value = np.asarray(box, dtype=np.float64)
            if key in source and not np.array_equal(source[key], value):
                raise ValueError(f"conflicting source box for {key}")
            source.setdefault(key, value.copy())
            track_frames.setdefault(track_key, set()).add(int(timestamp))
    filtered: dict[tuple[str, str, int], NDArray[np.float64]] = {}
    for track_key, timestamps in track_frames.items():
        state: NDArray[np.float64] | None = None
        for timestamp in sorted(timestamps):
            key = (*track_key, timestamp)
            box = source[key]
            size = np.asarray([box[2] - box[0] + 1.0, box[3] - box[1] + 1.0])
            observed = np.log(size)
            state = observed if state is None else alpha * observed + (1.0 - alpha) * state
            smoothed_size = np.exp(state)
            cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            smoothed = np.asarray(
                [
                    cx - 0.5 * smoothed_size[0] + 0.5,
                    cy - 0.5 * smoothed_size[1] + 0.5,
                    cx + 0.5 * smoothed_size[0] - 0.5,
                    cy + 0.5 * smoothed_size[1] - 0.5,
                ]
            )
            filtered[key] = scale_box(smoothed, 1.0)
    return [
        np.asarray(
            [filtered[(str(seq), str(track), int(timestamp))] for timestamp in times]
        ).reshape(-1, 4)
        for seq, track, times in zip(sequence_ids, track_ids, frame_times, strict=True)
    ]


def load_partition(path: Path) -> tuple[set[str], set[str], str]:
    """Validate the identity-only WP7 partition before opening any dataset."""
    partition = json.loads(path.read_text(encoding="utf-8"))
    development = set(map(str, partition["development_sequence_ids"]))
    sealed = set(map(str, partition["sealed_sequence_ids"]))
    if len(development) != 32 or len(sealed) != 8 or development & sealed:
        raise ValueError("WP7 partition must contain disjoint 32 development / 8 sealed IDs")
    if len(development | sealed) != 40:
        raise ValueError("WP7 partition must cover exactly TRAIN40")
    return development, sealed, sha256(path)


def load_states() -> tuple[dict[int, dict[str, Any]], dict[str, str]]:
    """Load frozen OOF heads without forwarding any sealed row."""
    import torch

    torch.set_num_threads(2)
    states: dict[int, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    for fold in FOLDS:
        path = Path("operational/matched_outer/run") / f"fold{fold}" / "box_head_seed7.state.pt"
        states[fold] = torch.load(path, map_location="cpu", weights_only=True)
        hashes[str(fold)] = sha256(path)
    return states, hashes


def fold_lookup() -> dict[str, int]:
    """Map all TRAIN40 identities to their frozen exterior fold."""
    protocol = json.loads(
        Path("docs/sota_20261121/matched_outer/PROTOCOL.json").read_text(encoding="utf-8")
    )
    return {
        str(sequence): fold
        for fold in FOLDS
        for sequence in protocol["outer_design"][f"fold_{fold}"]
    }


def predict(
    folds: NDArray[Any], raw: NDArray[Any], states: dict[int, dict[str, Any]]
) -> NDArray[np.float64]:
    """Predict development rows with each row's frozen excluded-fold head."""
    arrays = {
        "features": np.zeros((len(raw), 20), dtype=np.float32),
        "rgb_width_logits": np.zeros((len(raw), 2), dtype=np.float32),
        "geometry_raw": raw,
        "geometry_g": learned_inputs(raw),
    }
    output = np.full(len(raw), np.nan)
    for fold in FOLDS:
        rows = np.flatnonzero(np.asarray(folds) == fold)
        x, anchor, width = design(VARIANTS["GEO_LEARNED"], arrays, rows)
        output[rows] = predict_head(states[fold], x, anchor, width)["ttc"]
    if not np.isfinite(output).all():
        raise RuntimeError("some development row did not receive a prediction")
    return output


def summarize_arm(
    name: str,
    truth: NDArray[Any],
    prediction: NDArray[Any],
    groups: NDArray[Any],
    iou: NDArray[Any],
) -> dict[str, Any]:
    mids = row_mid(truth, prediction)
    absolute = np.abs(np.asarray(prediction) - np.asarray(truth))
    return {
        "arm": name,
        "rows": len(truth),
        "overall": bootstrap_overall(mids, band_index(truth), groups, seed=SEED),
        "mae_seconds": cluster_mean_ci(absolute, groups),
        "relative_error": cluster_mean_ci(absolute / np.abs(truth), groups),
        "iou_current": {"mean": float(np.mean(iou)), "median": float(np.median(iou))},
    }


def paired_delta(
    truth: NDArray[Any], candidate: NDArray[Any], control: NDArray[Any], groups: NDArray[Any]
) -> dict[str, Any]:
    return bootstrap_overall(
        row_mid(truth, candidate) - row_mid(truth, control),
        band_index(truth),
        groups,
        seed=SEED,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument(
        "--partition", type=Path, default=Path("docs/sota_20261121/detector/PARTITION.json")
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("artifacts/sota_20261121/box_tolerance/followup"),
    )
    parser.add_argument(
        "--docs", type=Path, default=Path("docs/sota_20261121/box_tolerance")
    )
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    started = time.time()
    development, sealed, partition_sha = load_partition(args.partition)
    states, weight_hashes = load_states()
    columns = [
        "sample_token", "sequence_id", "track_id", "timestamp_us",
        "frame_timestamps_us", "boxes_xyxy",
    ]
    frame = pd.read_parquet(
        args.train_data, columns=columns,
        filters=[("sequence_id", "in", sorted(development))],
    )
    annotations = pd.read_parquet(
        args.annotations, columns=["sample_token", "sequence_id", "ttc"],
        filters=[("sequence_id", "in", sorted(development))],
    )
    data_ids = set(frame["sequence_id"].astype(str))
    target_ids = set(annotations["sequence_id"].astype(str))
    if data_ids != development or target_ids != development:
        raise ValueError("filtered parquets do not contain exactly the 32 development IDs")
    if data_ids & sealed or target_ids & sealed:
        raise RuntimeError("sealed identity entered follow-up data")
    annotations = annotations.set_index("sample_token")
    truth = annotations.loc[frame["sample_token"].astype(str), "ttc"].to_numpy(np.float64)
    sequences = frame["sequence_id"].astype(str).tolist()
    groups = np.asarray(sequences)
    tracks = frame["track_id"].astype(str).tolist()
    row_times = frame["timestamp_us"].to_numpy(np.int64)
    histories_t = [np.asarray(value, dtype=np.int64) for value in frame["frame_timestamps_us"]]
    clean_boxes = [np.stack(value).astype(np.float64) for value in frame["boxes_xyxy"]]
    validate_histories(row_times, histories_t, clean_boxes)
    lookup = fold_lookup()
    folds = np.asarray([lookup[group] for group in groups], dtype=np.int64)
    jitter_boxes = perturb_histories(
        sequences, tracks, histories_t, clean_boxes,
        family="independent_frame", level=0.05, seed=SEED,
    )
    clean_ema_boxes = causal_log_size_ema(sequences, tracks, histories_t, clean_boxes)
    jitter_ema_boxes = causal_log_size_ema(sequences, tracks, histories_t, jitter_boxes)
    box_arms = {
        "clean_control": clean_boxes,
        "clean_ema": clean_ema_boxes,
        "jitter5_control": jitter_boxes,
        "jitter5_ema": jitter_ema_boxes,
    }
    predictions: dict[str, NDArray[np.float64]] = {}
    arms: list[dict[str, Any]] = []
    current_clean = np.stack([boxes[-1] for boxes in clean_boxes])
    for name, boxes in box_arms.items():
        raw, disagreements = compute_table(sequences, tracks, row_times, histories_t, boxes)
        if disagreements:
            raise ValueError(f"{name} has conflicting repeated physical frames")
        predictions[name] = predict(folds, raw, states)
        current = np.stack([history[-1] for history in boxes])
        arms.append(
            summarize_arm(name, truth, predictions[name], groups, box_iou(current_clean, current))
        )
        print(json.dumps({"arm": name, "overall": arms[-1]["overall"]["point"]}), flush=True)
    delta_clean = paired_delta(
        truth, predictions["clean_ema"], predictions["clean_control"], groups
    )
    delta_jitter = paired_delta(
        truth, predictions["jitter5_ema"], predictions["jitter5_control"], groups
    )
    success = bool(
        delta_jitter["point"] <= -20.0
        and delta_jitter["ci95_high"] < 0.0
        and delta_clean["point"] <= 3.0
    )
    protocol_path = args.docs / "FOLLOWUP_PROTOCOL.md"
    result = {
        "schema": "wp6_jitter_followup_ema_v1",
        "exploratory": True,
        "protocol_sha256": sha256(protocol_path),
        "partition_sha256": partition_sha,
        "development_sequence_ids": sorted(development),
        "sealed_data_sequence_ids_read": [],
        "sealed_overlap": 0,
        "population": {"rows": len(frame), "sequences": len(data_ids)},
        "alpha": ALPHA,
        "heads_may_have_seen_sealed_sequences_during_historical_training": True,
        "head_weight_sha256_by_fold": weight_hashes,
        "arms": arms,
        "paired_deltas_candidate_minus_control": {"clean": delta_clean, "jitter5": delta_jitter},
        "decision": {
            "success": success,
            "required_jitter_improvement": 20.0,
            "max_clean_degradation": 3.0,
        },
        "elapsed_seconds": time.time() - started,
        "private_test_read": False,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.docs / "FOLLOWUP_RESULTS.json"
    result_path.write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    prediction_path = args.output / "predictions.npz"
    np.savez_compressed(
        prediction_path, sample_token=frame["sample_token"].to_numpy(str), **predictions
    )
    (args.output / "RECEIPT.json").write_text(
        json.dumps(
            {
                "results_sha256": sha256(result_path),
                "predictions_sha256": sha256(prediction_path),
                "protocol_sha256": sha256(protocol_path),
                "partition_sha256": partition_sha,
                "sealed_data_sequence_ids_read": [],
                "sealed_overlap": 0,
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
