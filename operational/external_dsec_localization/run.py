"""Run the frozen event detector on the preregistered DSEC domain-shift screen."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401  # registers the DSEC HDF5 compression filter
import numpy as np
import torch

from operational.event_detector226.train import CenterDetector, decode

CLASS_NAMES = (
    "pedestrian",
    "rider",
    "car",
    "bus",
    "truck",
    "bicycle",
    "motorcycle",
    "train",
)
VEHICLE_IDS = frozenset((2, 3, 4, 5, 6))
MODEL_WIDTH = 1280
MODEL_HEIGHT = 720
RASTER_WIDTH = 320
RASTER_HEIGHT = 180
WINDOW_US = 40_000
SCALE = 1.5
PAD_X = 160.0
CALENDAR_SIZE = 160


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iou_matrix(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    if not len(pred) or not len(target):
        return np.zeros((len(pred), len(target)), dtype=np.float64)
    left = np.maximum(pred[:, None, :2], target[None, :, :2])
    right = np.minimum(pred[:, None, 2:], target[None, :, 2:])
    wh = np.maximum(right - left, 0.0)
    intersection = wh[..., 0] * wh[..., 1]
    pred_area = np.prod(np.maximum(pred[:, 2:] - pred[:, :2], 0.0), axis=1)
    target_area = np.prod(np.maximum(target[:, 2:] - target[:, :2], 0.0), axis=1)
    union = pred_area[:, None] + target_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def greedy_matches(iou: np.ndarray, scores: np.ndarray, threshold: float) -> int:
    unmatched = set(range(iou.shape[1]))
    matches = 0
    for pred_index in np.argsort(-scores, kind="stable"):
        if not unmatched:
            break
        target_index = max(unmatched, key=lambda index: float(iou[pred_index, index]))
        if iou[pred_index, target_index] >= threshold:
            unmatched.remove(target_index)
            matches += 1
    return matches


def average_precision_50(
    frames: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
) -> float:
    total_gt = sum(len(target) for _, _, _, target in frames)
    candidates: list[tuple[float, int, int]] = []
    ious: dict[int, np.ndarray] = {}
    for frame_index, (_, pred, scores, target) in enumerate(frames):
        ious[frame_index] = iou_matrix(pred, target)
        candidates.extend(
            (float(score), frame_index, pred_index) for pred_index, score in enumerate(scores)
        )
    candidates.sort(key=lambda item: -item[0])
    used: dict[int, set[int]] = defaultdict(set)
    tp = np.zeros(len(candidates), dtype=np.float64)
    fp = np.ones(len(candidates), dtype=np.float64)
    for rank, (_, frame_index, pred_index) in enumerate(candidates):
        matrix = ious[frame_index]
        available = [i for i in range(matrix.shape[1]) if i not in used[frame_index]]
        if not available:
            continue
        target_index = max(available, key=lambda index: float(matrix[pred_index, index]))
        if matrix[pred_index, target_index] >= 0.5:
            used[frame_index].add(target_index)
            tp[rank] = 1.0
            fp[rank] = 0.0
    if total_gt == 0:
        return float("nan")
    recall = np.cumsum(tp) / total_gt
    precision = np.cumsum(tp) / np.maximum(np.cumsum(tp + fp), 1.0)
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    changes = np.flatnonzero(recall[1:] != recall[:-1]) + 1
    return float(np.sum((recall[changes] - recall[changes - 1]) * precision[changes]))


def summarize(frames: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]) -> dict[str, Any]:
    gt_count = sum(len(target) for _, _, _, target in frames)
    pred_count = sum(len(pred) for _, pred, _, _ in frames)
    matches = {threshold: 0 for threshold in (0.3, 0.5)}
    best: list[float] = []
    for _, pred, scores, target in frames:
        matrix = iou_matrix(pred, target)
        for threshold in matches:
            matches[threshold] += greedy_matches(matrix, scores, threshold)
        if len(target):
            best.extend(matrix.max(axis=0).tolist() if len(pred) else [0.0] * len(target))
    return {
        "frames": len(frames),
        "ground_truth_boxes": gt_count,
        "prediction_boxes": pred_count,
        "matched_iou_0_3": matches[0.3],
        "matched_iou_0_5": matches[0.5],
        "matched_recall_iou_0_3": matches[0.3] / gt_count if gt_count else None,
        "matched_recall_iou_0_5": matches[0.5] / gt_count if gt_count else None,
        "precision_iou_0_3": matches[0.3] / pred_count if pred_count else None,
        "precision_iou_0_5": matches[0.5] / pred_count if pred_count else None,
        "mean_best_iou_per_ground_truth": float(np.mean(best)) if best else None,
        "median_best_iou_per_ground_truth": float(np.median(best)) if best else None,
        "class_agnostic_ap50": average_precision_50(frames),
    }


def event_slice(
    handle: h5py.File, ms_to_idx: np.ndarray, start: int, end: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    start_ms = max(0, start // 1000)
    end_ms = min(len(ms_to_idx) - 1, end // 1000 + 1)
    begin = int(ms_to_idx[start_ms])
    finish = int(ms_to_idx[end_ms])
    timestamps = handle["events/t"][begin:finish]
    valid = (timestamps >= start) & (timestamps < end)
    return (
        handle["events/x"][begin:finish][valid],
        handle["events/y"][begin:finish][valid],
        handle["events/p"][begin:finish][valid],
    )


def raster(x: np.ndarray, y: np.ndarray, polarity: np.ndarray) -> np.ndarray:
    raster_x = np.floor((x.astype(np.float64) * SCALE + PAD_X) / 4.0).astype(np.int64)
    raster_y = np.floor((y.astype(np.float64) * SCALE) / 4.0).astype(np.int64)
    if (
        (raster_x < 0).any()
        or (raster_x >= RASTER_WIDTH).any()
        or (raster_y < 0).any()
        or (raster_y >= RASTER_HEIGHT).any()
    ):
        raise ValueError("transformed event lies outside the frozen model raster")
    index = ((polarity > 0).astype(np.int64) * RASTER_HEIGHT + raster_y) * RASTER_WIDTH
    index += raster_x
    counts = np.bincount(index, minlength=2 * RASTER_HEIGHT * RASTER_WIDTH).reshape(
        2, RASTER_HEIGHT, RASTER_WIDTH
    )
    return np.clip(np.log1p(counts) * 40.0, 0, 255).astype(np.uint8)


def transform_targets(rows: np.ndarray) -> np.ndarray:
    x1 = rows["x"].astype(np.float64) * SCALE + PAD_X
    y1 = rows["y"].astype(np.float64) * SCALE
    x2 = (rows["x"] + rows["w"]).astype(np.float64) * SCALE + PAD_X
    y2 = (rows["y"] + rows["h"]).astype(np.float64) * SCALE
    boxes = np.stack((x1, y1, x2, y2), axis=1)
    boxes[:, (0, 2)] = np.clip(boxes[:, (0, 2)], 0, MODEL_WIDTH - 1)
    boxes[:, (1, 3)] = np.clip(boxes[:, (1, 3)], 0, MODEL_HEIGHT - 1)
    return boxes


def run(args: argparse.Namespace) -> dict[str, Any]:
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if prereg["status"] != "frozen_before_detection_annotation_download_or_read":
        raise ValueError("unexpected preregistration status")
    if sha256(args.weights) != prereg["frozen_detector"]["sha256"]:
        raise ValueError("frozen detector hash mismatch")
    tracks = np.load(args.tracks, mmap_mode="r")
    unique_timestamps = np.unique(tracks["t"])
    model = CenterDetector()
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()
    torch.set_num_threads(1)
    frame_rows: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    vehicle_rows: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    per_frame: list[dict[str, Any]] = []
    inference_seconds = 0.0
    raster_seconds = 0.0
    event_counts: list[int] = []
    with h5py.File(args.events, "r") as handle:
        offset = int(handle["t_offset"][()])
        first_absolute = offset + int(handle["events/t"][0])
        last_absolute = offset + int(handle["events/t"][-1])
        eligible = unique_timestamps[
            (unique_timestamps - WINDOW_US >= first_absolute) & (unique_timestamps <= last_absolute)
        ]
        calendar_indices = np.linspace(
            0, len(eligible) - 1, min(CALENDAR_SIZE, len(eligible)), dtype=np.int64
        )
        calendar = eligible[np.unique(calendar_indices)]
        ms_to_idx = handle["ms_to_idx"][:]
        for timestamp_value in calendar:
            timestamp = int(timestamp_value)
            start = timestamp - offset - WINDOW_US
            end = timestamp - offset
            began = time.perf_counter()
            x, y, polarity = event_slice(handle, ms_to_idx, start, end)
            image = raster(x, y, polarity)
            raster_seconds += time.perf_counter() - began
            event_counts.append(len(x))
            tensor = torch.from_numpy(image[None]).float() / 255.0
            began = time.perf_counter()
            with torch.inference_mode():
                decoded = decode(model(tensor))[0]
            inference_seconds += time.perf_counter() - began
            prediction = np.asarray([row[:4] for row in decoded], dtype=np.float64)
            scores = np.asarray([row[4] for row in decoded], dtype=np.float64)
            gt_rows = tracks[tracks["t"] == timestamp]
            target = transform_targets(gt_rows)
            vehicle_target = transform_targets(
                gt_rows[np.isin(gt_rows["class_id"], tuple(VEHICLE_IDS))]
            )
            frame_rows.append((timestamp, prediction, scores, target))
            vehicle_rows.append((timestamp, prediction, scores, vehicle_target))
            per_frame.append(
                {
                    "timestamp_us": timestamp,
                    "events": len(x),
                    "ground_truth_boxes": len(target),
                    "vehicle_ground_truth_boxes": len(vehicle_target),
                    "predictions": len(prediction),
                    "mean_best_iou": float(iou_matrix(prediction, target).max(axis=0).mean())
                    if len(target)
                    else None,
                }
            )
    class_ids, class_counts = np.unique(tracks["class_id"], return_counts=True)
    result = {
        "schema_version": "phase_ttc_external_dsec_localization_result_v1",
        "status": "complete_descriptive_single_sequence_domain_shift_screen",
        "claim_boundary": prereg["claim_boundary"],
        "sequence_id": "thun_00_a",
        "calendar": {
            "eligible_timestamps": len(eligible),
            "selected_timestamps": len(frame_rows),
            "first_timestamp_us": int(frame_rows[0][0]),
            "last_timestamp_us": int(frame_rows[-1][0]),
        },
        "clock_and_frame_binding": {
            "event_t_offset_us": offset,
            "first_event_absolute_us": first_absolute,
            "last_event_absolute_us": last_absolute,
            "label_frame": "left distorted event view",
            "source_resolution": [640, 480],
            "model_resolution": [1280, 720],
            "scale": SCALE,
            "horizontal_padding_pixels": PAD_X,
        },
        "source_annotation_inventory": {
            "rows": len(tracks),
            "unique_timestamps": len(unique_timestamps),
            "class_rows": {
                CLASS_NAMES[int(class_id)]: int(count)
                for class_id, count in zip(class_ids, class_counts, strict=True)
            },
        },
        "metrics": {
            "all_classes": summarize(frame_rows),
            "vehicle_like_subset": summarize(vehicle_rows),
        },
        "timing": {
            "device": "cpu",
            "torch_threads": 1,
            "raster_total_seconds": raster_seconds,
            "inference_total_seconds": inference_seconds,
            "raster_mean_ms": 1000 * raster_seconds / len(frame_rows),
            "inference_mean_ms": 1000 * inference_seconds / len(frame_rows),
        },
        "events_per_window": {
            "mean": float(np.mean(event_counts)),
            "median": float(np.median(event_counts)),
            "minimum": int(np.min(event_counts)),
            "maximum": int(np.max(event_counts)),
        },
        "artifact_hashes": {
            "events_h5": sha256(args.events),
            "tracks_npy": sha256(args.tracks),
            "weights": sha256(args.weights),
            "preregistration": sha256(args.preregistration),
            "runner": sha256(Path(__file__)),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "h5py": h5py.__version__,
        },
        "per_frame_diagnostics": per_frame,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
