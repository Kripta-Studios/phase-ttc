"""Score the frozen dual 16+16 detector and fixed one-tick carry on DSEC."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import torch

from operational.event_detector226.train import CenterDetector, decode
from operational.event_detector_memory.selection import compete, dual_rows, memory_rows
from operational.external_dsec_localization.run import (
    CALENDAR_SIZE,
    CLASS_NAMES,
    VEHICLE_IDS,
    WINDOW_US,
    event_slice,
    iou_matrix,
    raster,
    sha256,
    summarize,
    transform_targets,
)


def load_model(path: Path, expected_sha256: str) -> CenterDetector:
    if sha256(path) != expected_sha256:
        raise ValueError(f"weight hash mismatch: {path}")
    model = CenterDetector()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def infer(model: CenterDetector, image: np.ndarray) -> list[list[float]]:
    tensor = torch.from_numpy(image[None]).float() / 255.0
    with torch.inference_mode():
        return decode(model(tensor))[0]


def per_reference_any_box_eligibility(
    candidate: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    baseline: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
    threshold: float = 0.5,
) -> dict[str, int]:
    common = gained = lost = neither = 0
    for candidate_frame, baseline_frame in zip(candidate, baseline, strict=True):
        if candidate_frame[0] != baseline_frame[0] or not np.array_equal(
            candidate_frame[3], baseline_frame[3]
        ):
            raise ValueError("per-reference eligibility frames differ")
        target = candidate_frame[3]
        candidate_iou = iou_matrix(candidate_frame[1], target)
        baseline_iou = iou_matrix(baseline_frame[1], target)
        candidate_hit = (
            candidate_iou.max(axis=0) >= threshold
            if len(candidate_frame[1])
            else np.zeros(len(target), dtype=bool)
        )
        baseline_hit = (
            baseline_iou.max(axis=0) >= threshold
            if len(baseline_frame[1])
            else np.zeros(len(target), dtype=bool)
        )
        common += int(np.sum(candidate_hit & baseline_hit))
        gained += int(np.sum(candidate_hit & ~baseline_hit))
        lost += int(np.sum(~candidate_hit & baseline_hit))
        neither += int(np.sum(~candidate_hit & ~baseline_hit))
    return {"common": common, "gained": gained, "lost": lost, "neither": neither}


def run(args: argparse.Namespace) -> dict[str, Any]:
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    if amendment["status"] != "frozen_before_dual_or_carry_predictions":
        raise ValueError("unexpected amendment status")
    frozen_model = load_model(args.frozen_weights, amendment["weights"]["frozen"]["sha256"])
    candidate_model = load_model(
        args.candidate_weights, amendment["weights"]["augmented"]["sha256"]
    )
    torch.set_num_threads(1)
    tracks = np.load(args.tracks, mmap_mode="r")
    unique_timestamps = np.unique(tracks["t"])
    frames: dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = {
        "frozen_event": [],
        "dual_16_16": [],
        "carry_previous": [],
    }
    vehicle_frames: dict[str, list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = {
        name: [] for name in frames
    }
    timing = {"frozen_inference_seconds": 0.0, "candidate_inference_seconds": 0.0}
    counts = {
        "processed_history_ticks": 0,
        "scored_ticks": 0,
        "first_tick_empty_carry": True,
    }
    per_frame: list[dict[str, Any]] = []
    with h5py.File(args.events, "r") as handle:
        offset = int(handle["t_offset"][()])
        first_absolute = offset + int(handle["events/t"][0])
        last_absolute = offset + int(handle["events/t"][-1])
        eligible = unique_timestamps[
            (unique_timestamps - WINDOW_US >= first_absolute) & (unique_timestamps <= last_absolute)
        ]
        selected_indices = np.unique(
            np.linspace(0, len(eligible) - 1, min(CALENDAR_SIZE, len(eligible)), dtype=np.int64)
        )
        selected = {int(eligible[index]) for index in selected_indices}
        ms_to_idx = handle["ms_to_idx"][:]
        previous_dual: list[list[float]] = []
        for timestamp_value in eligible:
            timestamp = int(timestamp_value)
            start = timestamp - offset - WINDOW_US
            end = timestamp - offset
            x, y, polarity = event_slice(handle, ms_to_idx, start, end)
            image = raster(x, y, polarity)
            began = time.perf_counter()
            frozen = infer(frozen_model, image)
            timing["frozen_inference_seconds"] += time.perf_counter() - began
            began = time.perf_counter()
            candidate = infer(candidate_model, image)
            timing["candidate_inference_seconds"] += time.perf_counter() - began
            current = dual_rows(frozen, candidate)
            carry = compete(current, memory_rows(previous_dual))
            was_empty = not previous_dual
            previous_dual = current
            counts["processed_history_ticks"] += 1
            if timestamp not in selected:
                continue
            gt_rows = tracks[tracks["t"] == timestamp]
            target = transform_targets(gt_rows)
            vehicle_target = transform_targets(
                gt_rows[np.isin(gt_rows["class_id"], tuple(VEHICLE_IDS))]
            )
            diagnostic: dict[str, Any] = {
                "timestamp_us": timestamp,
                "empty_carry_input": was_empty,
                "ground_truth_boxes": len(target),
                "vehicle_ground_truth_boxes": len(vehicle_target),
                "proposal_counts": {},
            }
            for name, rows in (
                ("frozen_event", frozen),
                ("dual_16_16", current),
                ("carry_previous", carry),
            ):
                pred = np.asarray([row[:4] for row in rows], dtype=np.float64)
                scores = np.asarray([row[4] for row in rows], dtype=np.float64)
                frames[name].append((timestamp, pred, scores, target))
                vehicle_frames[name].append((timestamp, pred, scores, vehicle_target))
                diagnostic["proposal_counts"][name] = len(rows)
            per_frame.append(diagnostic)
            counts["scored_ticks"] += 1
    class_ids, class_counts = np.unique(tracks["class_id"], return_counts=True)
    return {
        "schema_version": "phase_ttc_external_dsec_dual_carry_result_v1",
        "status": "complete_retrospective_after_single_detector_label_exposure",
        "exposure_note": amendment["exposure_note"],
        "sequence_id": "thun_00_a",
        "calendar": {
            "eligible_timestamps": len(eligible),
            "selected_timestamps": len(selected),
            "identical_to_single_detector_calendar": [
                int(value) for value in eligible[selected_indices]
            ]
            == [frame[0] for frame in frames["dual_16_16"]],
        },
        "history": counts,
        "source_annotation_inventory": {
            "rows": len(tracks),
            "unique_timestamps": len(unique_timestamps),
            "class_rows": {
                CLASS_NAMES[int(class_id)]: int(count)
                for class_id, count in zip(class_ids, class_counts, strict=True)
            },
        },
        "metrics": {
            name: {
                "all_classes": summarize(frames[name]),
                "vehicle_like_subset": summarize(vehicle_frames[name]),
            }
            for name in frames
        },
        "per_reference_any_box_eligibility_iou_0_5": {
            "definition": (
                "Each GT box is independently eligible when any proposal reaches IoU "
                ">= 0.5; unlike primary metrics, this diagnostic is not one-to-one "
                "greedy matching."
            ),
            "dual_16_16_vs_frozen_event": per_reference_any_box_eligibility(
                frames["dual_16_16"], frames["frozen_event"]
            ),
            "carry_previous_vs_frozen_event": per_reference_any_box_eligibility(
                frames["carry_previous"], frames["frozen_event"]
            ),
            "carry_previous_vs_dual_16_16": per_reference_any_box_eligibility(
                frames["carry_previous"], frames["dual_16_16"]
            ),
        },
        "timing": {
            **timing,
            "processed_ticks": len(eligible),
            "frozen_inference_mean_ms": 1000 * timing["frozen_inference_seconds"] / len(eligible),
            "candidate_inference_mean_ms": 1000
            * timing["candidate_inference_seconds"]
            / len(eligible),
        },
        "artifact_hashes": {
            "events_h5": sha256(args.events),
            "tracks_npy": sha256(args.tracks),
            "frozen_weights": sha256(args.frozen_weights),
            "candidate_weights": sha256(args.candidate_weights),
            "amendment": sha256(args.amendment),
            "runner": sha256(Path(__file__)),
        },
        "per_frame_diagnostics": per_frame,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--frozen-weights", type=Path, required=True)
    parser.add_argument("--candidate-weights", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
