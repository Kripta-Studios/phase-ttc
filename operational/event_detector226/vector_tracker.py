"""Batch-vectorized association costs for the persistent CPU tracker.

The lifecycle, prediction, Hungarian assignment, output ordering and identity allocation mirror
``PersistentCausalTracker``.  Only the dense track-by-detection cost construction is batched.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from e_jepa_ttc.detection.causal_tracker import (
    DetectionObservation,
    Square,
    TrackAssignment,
    TrackerUpdate,
    TrackState,
)
from operational.detector.track_followup.run import TRACKER_CONFIG
from operational.detector.track_followup.tracker import PersistentCausalTracker
from operational.event_detector226.fast_tracker import ScalarCostTracker


class VectorCostTracker(PersistentCausalTracker):
    """Persistent tracker with one NumPy cost kernel per frame."""

    def _cost_matrix(
        self,
        predicted: list[Square],
        track_classes: list[str],
        detections: list[DetectionObservation],
    ) -> NDArray[np.float64]:
        """Return gated costs, using infinity for forbidden associations."""
        shape = (len(predicted), len(detections))
        if not predicted or not detections:
            return np.full(shape, np.inf, dtype=np.float64)
        p = np.asarray(predicted, dtype=np.float64)
        d = np.asarray([item.event_square for item in detections], dtype=np.float64)
        pw = p[:, 2] - p[:, 0]
        ph = p[:, 3] - p[:, 1]
        dw = d[:, 2] - d[:, 0]
        dh = d[:, 3] - d[:, 1]

        intersection_w = np.maximum(
            0.0, np.minimum(p[:, None, 2], d[None, :, 2]) - np.maximum(p[:, None, 0], d[None, :, 0])
        )
        intersection_h = np.maximum(
            0.0, np.minimum(p[:, None, 3], d[None, :, 3]) - np.maximum(p[:, None, 1], d[None, :, 1])
        )
        intersection = intersection_w * intersection_h
        union = pw[:, None] * ph[:, None] + dw[None, :] * dh[None, :] - intersection
        overlap = intersection / np.maximum(union, 1e-12)

        pcx = (p[:, 0] + p[:, 2]) * 0.5
        pcy = (p[:, 1] + p[:, 3]) * 0.5
        dcx = (d[:, 0] + d[:, 2]) * 0.5
        dcy = (d[:, 1] + d[:, 3]) * 0.5
        center = np.hypot(pcx[:, None] - dcx[None, :], pcy[:, None] - dcy[None, :])
        center /= np.hypot(pw, ph)[:, None]
        scale = (
            np.abs(np.log(pw)[:, None] - np.log(dw)[None, :])
            + np.abs(np.log(ph)[:, None] - np.log(dh)[None, :])
        ) / (2.0 * math.log(2.0))
        value = (
            self.iou_weight * (1.0 - overlap)
            + self.center_weight * np.minimum(center, 1.0)
            + self.scale_weight * np.minimum(scale, 1.0)
        )
        same_class = np.equal(
            np.asarray(track_classes, dtype=object)[:, None],
            np.asarray([item.class_name for item in detections], dtype=object)[None, :],
        )
        spatial_gate = (overlap >= self.minimum_iou) | (center <= self.maximum_center_distance)
        allowed = same_class & spatial_gate & (value <= self.maximum_cost)
        return np.where(allowed, value, np.inf)

    def update(self, timestamp_us: int, detections: list[DetectionObservation]) -> TrackerUpdate:
        """Consume one frame with the original lifecycle and batched costs."""
        if isinstance(timestamp_us, bool) or not isinstance(timestamp_us, int):
            raise ValueError("timestamp_us must be integer microseconds")
        if self._last_timestamp_us is not None and timestamp_us <= self._last_timestamp_us:
            raise ValueError("tracker timestamps must increase strictly")
        identifiers = [item.detection_id for item in detections]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("detection IDs must be unique within a frame")
        if (
            self._last_timestamp_us is not None
            and timestamp_us - self._last_timestamp_us > self.max_gap_us
        ):
            self._tracks = {
                key: replace(track, state=TrackState.CLOSED)
                if track.state != TrackState.CLOSED
                else track
                for key, track in self._tracks.items()
            }
        candidates = [
            track
            for track in self.tracks
            if track.state in (TrackState.TENTATIVE, TrackState.CONFIRMED, TrackState.LOST)
            and track.missed <= self.lost_ttl_frames
        ]
        predicted = [self._predict(track, timestamp_us) for track in candidates]
        costs = self._cost_matrix(predicted, [track.class_name for track in candidates], detections)
        accepted: dict[int, tuple[int, float]] = {}
        if costs.size and np.isfinite(costs).any():
            rows, columns = linear_sum_assignment(np.where(np.isfinite(costs), costs, 1e6))
            for track_index, detection_index in zip(rows.tolist(), columns.tolist(), strict=True):
                if np.isfinite(costs[track_index, detection_index]):
                    accepted[detection_index] = (
                        track_index,
                        float(costs[track_index, detection_index]),
                    )
        matched: set[str] = set()
        assignments = []
        for detection_index, detection in enumerate(detections):
            if detection_index not in accepted:
                track = self._new_track(detection, timestamp_us)
                assignments.append(TrackAssignment(detection, track, "new", None, ""))
                matched.add(track.object_id)
                continue
            track_index, value = accepted[detection_index]
            old = candidates[track_index]
            hits = old.hits + 1
            track = replace(
                old,
                state=TrackState.CONFIRMED if hits >= self.confirm_hits else TrackState.TENTATIVE,
                hits=hits,
                missed=0,
                last_timestamp_us=timestamp_us,
                event_square=detection.event_square,
                rgb_square=detection.rgb_square,
            )
            self._tracks[track.object_id] = track
            history = self._history[track.object_id]
            history.append((timestamp_us, detection.event_square))
            del history[:-2]
            matched.add(track.object_id)
            assignments.append(TrackAssignment(detection, track, "matched", value, ""))
        for key, track in tuple(self._tracks.items()):
            if key in matched or track.state == TrackState.CLOSED:
                continue
            missed = track.missed + 1
            self._tracks[key] = replace(
                track,
                state=TrackState.CLOSED if missed > self.lost_ttl_frames else TrackState.LOST,
                missed=missed,
            )
        self._last_timestamp_us = timestamp_us
        return TrackerUpdate(timestamp_us, tuple(assignments), self.tracks)


def _frames(payload: dict[str, Any]) -> list[tuple[str, int, list[DetectionObservation]]]:
    frames = []
    for sequence in sorted(payload):
        for stamp, boxes in sorted(payload[sequence].items(), key=lambda item: int(item[0])):
            observations = [
                DetectionObservation(str(index), "object", float(box[4]), tuple(box[:4]))
                for index, box in enumerate(boxes)
                if box[2] > box[0] and box[3] > box[1] and box[4] >= 0
            ]
            frames.append((sequence, int(stamp), observations))
    return frames


def benchmark(proposals: Path) -> dict[str, Any]:
    """Compare original, scalar and vector trackers on every saved smoke frame."""
    frames = _frames(json.loads(proposals.read_text(encoding="utf-8")))
    if len(frames) != 320:
        raise ValueError(f"expected 320 smoke frames, got {len(frames)}")
    outputs: dict[str, list[dict[str, Any]]] = {}
    timings: dict[str, list[float]] = {}
    trackers = {
        "original": PersistentCausalTracker,
        "scalar": ScalarCostTracker,
        "vector": VectorCostTracker,
    }
    for name, tracker_type in trackers.items():
        current_sequence = None
        tracker = tracker_type(**TRACKER_CONFIG)
        records, elapsed = [], []
        for sequence, stamp, observations in frames:
            if sequence != current_sequence:
                tracker = tracker_type(**TRACKER_CONFIG)
                current_sequence = sequence
            start = perf_counter_ns()
            update = tracker.update(stamp, observations)
            elapsed.append((perf_counter_ns() - start) / 1e6)
            records.append(
                {
                    "noncost": (
                        update.timestamp_us,
                        tuple(
                            (
                                item.detection,
                                item.track,
                                item.association_status,
                                item.rejection_reason,
                            )
                            for item in update.assignments
                        ),
                        update.tracks,
                    ),
                    "costs": tuple(item.association_cost for item in update.assignments),
                }
            )
        outputs[name], timings[name] = records, elapsed
    reference = outputs["original"]
    parity = {}
    for name in ("scalar", "vector"):
        outputs_equal = all(
            left["noncost"] == right["noncost"]
            for left, right in zip(reference, outputs[name], strict=True)
        )
        differences = [
            abs(float(left_cost) - float(right_cost))
            for left, right in zip(reference, outputs[name], strict=True)
            for left_cost, right_cost in zip(left["costs"], right["costs"], strict=True)
            if left_cost is not None and right_cost is not None
        ]
        parity[name] = {
            "all_noncost_outputs_exact": outputs_equal,
            "maximum_abs_association_cost_difference": max(differences, default=0.0),
        }
        if not outputs_equal:
            raise ValueError(f"{name} tracker changed smoke outputs or identities")
    metrics = {
        name: {
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "mean_ms": float(np.mean(values)),
            "maximum_ms": float(np.max(values)),
        }
        for name, values in timings.items()
    }
    return {
        "frames": len(frames),
        "sequences": len({frame[0] for frame in frames}),
        "detections_per_frame": 32,
        "parity": parity,
        "tracking_latency": metrics,
        "vector_speedup_p95_vs_original": metrics["original"]["p95_ms"]
        / metrics["vector"]["p95_ms"],
        "vector_speedup_p95_vs_scalar": metrics["scalar"]["p95_ms"]
        / metrics["vector"]["p95_ms"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = benchmark(args.proposals)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
