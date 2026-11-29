"""Attribute a fixed agreement rule's pooled paired MiD and MAE to whole routes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from operational.phase_geometry.metrics import WEIGHT_VECTOR, band_index, failed, row_mid


def effects(path: Path, control: str, candidate: str) -> dict:
    """Decompose the official band-weighted difference without assuming equal route lengths."""
    with np.load(path, allow_pickle=False) as data:
        target = data["truth_ttc"]
        base, trial = data[control], data[candidate]
        seq, tokens = data["sequence_id"].astype(str), data["sample_token"].astype(str)
    if len(set(tokens)) != len(tokens) or any(a.shape != target.shape for a in (base, trial, seq)):
        raise ValueError("Expected one aligned prediction per unique query")
    mid = row_mid(target, trial) - row_mid(target, base)
    seconds = np.abs(target - trial) - np.abs(target - base)
    band = band_index(target)
    if np.any(failed(base) | failed(trial)) or not np.all(np.isfinite(mid) & np.isfinite(seconds)):
        raise ValueError("A missing, failed or non-finite pair requires a separate accounting")

    def weights(bands: np.ndarray) -> np.ndarray:
        counts = np.bincount(bands, minlength=len(WEIGHT_VECTOR))
        if not np.all(counts):
            raise ValueError("A TTC band is missing from the evaluation population")
        return WEIGHT_VECTOR[bands] / counts[bands]

    weighted_mid = mid * weights(band)
    rows = []
    for route in np.unique(seq):
        member = seq == route
        rows.append(
            {
                "sequence_id": str(route),
                "rows": int(member.sum()),
                "contribution_to_pooled_delta_mid": float(weighted_mid[member].sum()),
                "route_delta_mae_s": float(seconds[member].mean()),
                "delta_mid_without_route": float(np.dot(mid[~member], weights(band[~member]))),
                "delta_mae_s_without_route": float(seconds[~member].mean()),
            }
        )
    return {
        "prediction_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(seq),
        "sequences": len(rows),
        "candidate": candidate,
        "control": control,
        "delta_mid": float(weighted_mid.sum()),
        "delta_mae_s": float(seconds.mean()),
        "routes_contributing_to_lower_mid": sum(
            r["contribution_to_pooled_delta_mid"] < 0 for r in rows
        ),
        "routes_with_lower_mae": sum(r["route_delta_mae_s"] < 0 for r in rows),
        "routes_with_higher_mae": sum(r["route_delta_mae_s"] > 0 for r in rows),
        "leave_one_route_out_delta_mid_range": [
            f(r["delta_mid_without_route"] for r in rows) for f in (min, max)
        ],
        "routes": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--control", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = effects(args.predictions, args.control, args.candidate)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
