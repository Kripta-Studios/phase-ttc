"""Estimate paired differences in TTC coverage, resampling complete development routes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from operational import per_object_events as pilot
from operational.detector.track_followup.run import _matched_predictions
from operational.event_detector226.evaluate import HEAD


def summarize(prediction: Path, score: Path, garl_root: Path) -> dict:
    frozen = json.loads(score.read_bytes())
    digest = hashlib.sha256(prediction.read_bytes()).hexdigest()
    lineage = frozen["lineage"]
    if lineage.get("predictions_sha256", lineage.get("measurement_sha256")) != digest:
        raise ValueError("Predictions differ from the scored panel")
    data = json.loads(prediction.read_bytes())
    if "schedule" in data:
        frames_by_arm = data["frames"]
        schedule = {s: times[8:] for s, times in data["schedule"].items()}
    else:
        frames_by_arm = data["emissions"]
        schedule = {
            s: [(t, t) for t in sorted(map(int, ticks))]
            for s, ticks in frames_by_arm["dual_16_16"].items()
        }
    truth = pilot.references(garl_root, schedule)
    sequences = sorted(schedule)
    denominators = np.array([sum(map(len, truth[s].values())) for s in sequences])
    counts = {}
    for arm, frames in frames_by_arm.items():
        if set(frames) != set(schedule) or any(
            set(map(int, frames[s])) != {int(t) for t, _ in schedule[s]} for s in schedule
        ):
            raise ValueError("Emitter arms use different scored instants")
        by_route = []
        for s in sequences:
            matches = _matched_predictions({s: frames[s]}, {s: truth[s]}, 0.5)
            by_route.append(
                sum(
                    target is not None
                    and np.isfinite(target)
                    and row["ttc"].get(HEAD) is not None
                    and np.isfinite(row["ttc"][HEAD])
                    for row, target in matches.values()
                )
            )
        counts[arm] = np.asarray(by_route, dtype=int)
        if counts[arm].sum() != frozen["arms"][arm]["valid_ttc"]:
            raise ValueError(f"Independent route sums disagree with {arm} coverage")
    draws = np.random.default_rng(20261129).integers(
        0, len(sequences), size=(10_000, len(sequences))
    )
    comparisons = {}
    for arm, base in (
        ("carry_previous", "dual_16_16"),
        ("event_corrected_previous", "dual_16_16"),
        ("event_corrected_previous", "carry_previous"),
    ):
        delta = counts[arm] - counts[base]
        sampled = 100 * delta[draws].sum(axis=1) / denominators[draws].sum(axis=1)
        comparisons[f"{arm}_minus_{base}"] = {
            "delta_percentage_points": float(100 * delta.sum() / denominators.sum()),
            "ci95_percentage_points": np.quantile(sampled, [0.025, 0.975]).tolist(),
            "routes_gain": int((delta > 0).sum()),
            "routes_loss": int((delta < 0).sum()),
            "routes_tied": int((delta == 0).sum()),
        }
    return {
        "predictions_sha256": digest,
        "unit": "whole route",
        "seed": 20261129,
        "replicates": len(draws),
        "observations": int(denominators.sum()),
        "routes": sequences,
        "denominators": denominators.tolist(),
        "valid": {a: v.tolist() for a, v in counts.items()},
        "contrasts": comparisons,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "score", "garl-root", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    result = summarize(args.predictions, args.score, args.garl_root)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
