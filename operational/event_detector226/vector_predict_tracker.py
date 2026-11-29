"""Opt-in scalar-motion predictor for the frozen vector-cost tracker.

This module does not alter ``VectorCostTracker``.  It removes temporary NumPy arrays from the
per-track constant-velocity prediction while retaining the same lifecycle and batch cost kernel.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from e_jepa_ttc.detection.causal_tracker import Square, Track
from operational.detector.track_followup.run import TRACKER_CONFIG
from operational.event_detector226.vector_tracker import VectorCostTracker, _frames


class FastPredictVectorTracker(VectorCostTracker):
    """Vector-cost tracker with allocation-free per-track motion prediction."""

    def _predict(self, track: Track, timestamp_us: int) -> Square:
        history = self._history[track.object_id]
        if len(history) < 2:
            return history[-1][1]
        (earlier_time, earlier), (last_time, last) = history[-2:]
        elapsed = last_time - earlier_time
        if elapsed <= 0:
            return last
        horizon = min(timestamp_us - last_time, self.prediction_horizon_steps * elapsed)
        ratio = horizon / elapsed
        ew, eh = earlier[2] - earlier[0], earlier[3] - earlier[1]
        lw, lh = last[2] - last[0], last[3] - last[1]
        ecx, ecy = (earlier[0] + earlier[2]) * 0.5, (earlier[1] + earlier[3]) * 0.5
        lcx, lcy = (last[0] + last[2]) * 0.5, (last[1] + last[3]) * 0.5
        cx = lcx + (lcx - ecx) * ratio
        cy = lcy + (lcy - ecy) * ratio
        width = math.exp(math.log(lw) + (math.log(lw) - math.log(ew)) * ratio)
        height = math.exp(math.log(lh) + (math.log(lh) - math.log(eh)) * ratio)
        return (cx - width * 0.5, cy - height * 0.5, cx + width * 0.5, cy + height * 0.5)


def _run(tracker_type: type[VectorCostTracker], frames: list[tuple]) -> tuple[list, list[float]]:
    current_sequence = None
    tracker = tracker_type(**TRACKER_CONFIG)
    outputs, elapsed = [], []
    for sequence, stamp, observations in frames:
        if sequence != current_sequence:
            tracker = tracker_type(**TRACKER_CONFIG)
            current_sequence = sequence
        start = perf_counter_ns()
        update = tracker.update(stamp, observations)
        elapsed.append((perf_counter_ns() - start) / 1e6)
        outputs.append(
            {
                "noncost": (
                    update.timestamp_us,
                    tuple(
                        (
                            item.detection,
                            item.track,
                            item.association_status,
                            item.ambiguity_reason,
                        )
                        for item in update.assignments
                    ),
                    update.tracks,
                ),
                "costs": tuple(item.association_cost for item in update.assignments),
            }
        )
    return outputs, elapsed


def benchmark_predictor(proposals: Path) -> dict[str, Any]:
    """Compare the opt-in predictor to the hash-frozen vector tracker on smoke."""
    frames = _frames(json.loads(proposals.read_text(encoding="utf-8")))
    if len(frames) != 320:
        raise ValueError(f"expected 320 smoke frames, got {len(frames)}")
    frozen, frozen_ms = _run(VectorCostTracker, frames)
    fast, fast_ms = _run(FastPredictVectorTracker, frames)
    outputs_equal = all(
        left["noncost"] == right["noncost"]
        for left, right in zip(frozen, fast, strict=True)
    )
    differences = [
        abs(float(left_cost) - float(right_cost))
        for left, right in zip(frozen, fast, strict=True)
        for left_cost, right_cost in zip(left["costs"], right["costs"], strict=True)
        if left_cost is not None and right_cost is not None
    ]
    if not outputs_equal:
        raise ValueError("fast predictor changes tracker outputs or identities")

    def timing(values: list[float]) -> dict[str, float]:
        return {
            "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "mean_ms": float(np.mean(values)),
            "maximum_ms": float(np.max(values)),
        }

    baseline, candidate = timing(frozen_ms), timing(fast_ms)
    return {
        "frames": len(frames),
        "frozen_vector_tracker_sha256": (
            "4cb43d949f7228f4abe9670dd942bfcbbecef5ec9f716a8e7e19e35c886e4927"
        ),
        "parity": {
            "all_noncost_outputs_exact": outputs_equal,
            "maximum_abs_association_cost_difference": max(differences, default=0.0),
        },
        "tracking_latency": {"frozen_vector": baseline, "fast_predict_vector": candidate},
        "fast_predict_speedup_p95": baseline["p95_ms"] / candidate["p95_ms"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = benchmark_predictor(args.proposals)
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
