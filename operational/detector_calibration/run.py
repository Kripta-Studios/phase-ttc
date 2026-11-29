"""Fit on pilot12, seal dev20 predictions, then score the frozen TTC calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from operational.detector.track_followup.run import _matched_predictions

HEADS = ("GEO_LEARNED", "GEO_ROBUST_AUG_CS")
PRIMARY = "GEO_LEARNED"
SEED = 20261129
REPLICATES = 10_000


def sha256(path: Path) -> str:
    """Return the streaming SHA-256 of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path: Path, value: object) -> None:
    """Write deterministic strict JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def verify_prediction_seal(predictions: Path, seal: Path) -> dict[str, Any]:
    """Verify prediction bytes before loading them."""
    receipt = json.loads(seal.read_text(encoding="utf-8"))
    expected = receipt.get("predictions_sha256", receipt.get("sha256"))
    if expected != sha256(predictions):
        raise ValueError("upstream prediction seal mismatch")
    if receipt.get("labels_opened") is True:
        raise ValueError("upstream predictions were not label-blind")
    return receipt


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2.0)])


def _pilot_rows(
    frames: Mapping[str, Any], truth: Mapping[str, Any], head: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    matches = _matched_predictions(frames, truth, 0.5)
    records = [
        (key[0], float(prediction["ttc"][head]), float(reference))
        for key, (prediction, reference) in sorted(matches.items())
        if prediction.get("ttc", {}).get(head) is not None
        and math.isfinite(float(reference))
        and math.isfinite(float(prediction["ttc"][head]))
    ]
    if not records:
        raise ValueError(f"pilot support is empty for {head}")
    groups = np.asarray([row[0] for row in records], dtype=str)
    prediction = np.asarray([row[1] for row in records], dtype=np.float64)
    target = np.asarray([row[2] for row in records], dtype=np.float64)
    counts = {group: int((groups == group).sum()) for group in np.unique(groups)}
    weights = np.asarray([1.0 / counts[group] for group in groups], dtype=np.float64)
    return groups, prediction, target, weights


def fit_models(
    pilot_predictions: Path,
    pilot_seal: Path,
    garl_root: Path,
    protocol: Path,
    output: Path,
) -> None:
    """Fit the two preregistered isotonic maps using pilot12 references only."""
    from sklearn.isotonic import IsotonicRegression

    from operational import per_object_events as pilot

    if output.exists():
        raise FileExistsError("calibration model artifact already exists")
    verify_prediction_seal(pilot_predictions, pilot_seal)
    run = json.loads(pilot_predictions.read_text(encoding="utf-8"))
    truth = pilot.references(garl_root, run["schedule"])
    if len(truth) != 12:
        raise ValueError("calibration requires exactly pilot12")
    models: dict[str, Any] = {}
    for head in HEADS:
        groups, prediction, target, weights = _pilot_rows(run["frames"], truth, head)
        estimator = IsotonicRegression(increasing=True, out_of_bounds="clip")
        estimator.fit(prediction, target, sample_weight=weights)
        models[head] = {
            "x_thresholds": estimator.X_thresholds_.tolist(),
            "y_thresholds": estimator.y_thresholds_.tolist(),
            "prior_weighted_median_ttc": _weighted_median(target, weights),
            "rows": len(target),
            "sequences": len(set(groups.tolist())),
            "sequence_weight_sums": {
                group: float(weights[groups == group].sum()) for group in sorted(set(groups))
            },
        }
    payload = {
        "schema": "phase_ttc_detector_calibration_models_v1",
        "status": "FIT_PILOT12_ONLY",
        "method": "isotonic_increasing_out_of_bounds_clip",
        "iou": 0.5,
        "primary_head": PRIMARY,
        "models": models,
        "lineage": {
            "protocol_sha256": sha256(protocol),
            "pilot_predictions_sha256": sha256(pilot_predictions),
            "pilot_seal_sha256": sha256(pilot_seal),
        },
        "dev20_references_opened": False,
    }
    save_json(output, payload)


def _calibrate(model: Mapping[str, Any], values: np.ndarray) -> np.ndarray:
    x = np.asarray(model["x_thresholds"], dtype=np.float64)
    y = np.asarray(model["y_thresholds"], dtype=np.float64)
    return np.interp(values, x, y, left=y[0], right=y[-1])


def predict_dev20(
    models_path: Path,
    dev20_predictions: Path,
    dev20_seal: Path,
    protocol: Path,
    output: Path,
    seal_output: Path,
) -> None:
    """Apply frozen calibrators without opening any dev20 reference."""
    if output.exists() or seal_output.exists():
        raise FileExistsError("dev20 calibrated prediction artifact already exists")
    upstream_seal = verify_prediction_seal(dev20_predictions, dev20_seal)
    models = json.loads(models_path.read_text(encoding="utf-8"))
    upstream = json.loads(dev20_predictions.read_text(encoding="utf-8"))
    if models.get("dev20_references_opened") is not False:
        raise ValueError("model artifact does not preserve dev20 blindness")
    frames = json.loads(json.dumps(upstream["arms"]["followup"]))
    emitted = {head: 0 for head in HEADS}
    for by_time in frames.values():
        for predictions in by_time.values():
            for prediction in predictions:
                original = prediction.get("ttc", {})
                prediction["calibration"] = {}
                for head in HEADS:
                    value = original.get(head)
                    if value is None or not math.isfinite(float(value)):
                        continue
                    model = models["models"][head]
                    calibrated = _calibrate(model, np.asarray([float(value)]))[0]
                    prediction["calibration"][head] = {
                        "original": float(value),
                        "isotonic": float(calibrated),
                        "prior": float(model["prior_weighted_median_ttc"]),
                    }
                    emitted[head] += 1
    payload = {
        "schema": "phase_ttc_detector_calibration_dev20_predictions_v1",
        "schedule": upstream["schedule"],
        "frames": frames,
        "timing_by_sequence": upstream["timing_by_sequence"],
        "emitted": emitted,
    }
    save_json(output, payload)
    save_json(
        seal_output,
        {
            "schema": "phase_ttc_detector_calibration_dev20_seal_v1",
            "predictions_sha256": sha256(output),
            "protocol_sha256": sha256(protocol),
            "models_sha256": sha256(models_path),
            "upstream_predictions_sha256": sha256(dev20_predictions),
            "upstream_seal_sha256": sha256(dev20_seal),
            "upstream_contract": upstream_seal.get("contract"),
            "dev20_references_opened": False,
        },
    )


def _evaluation_rows(
    frames: Mapping[str, Any], truth: Mapping[str, Any], head: str
) -> dict[str, list[tuple[float, float, float, float]]]:
    matches = _matched_predictions(frames, truth, 0.5)
    rows: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
    for key, (prediction, target) in sorted(matches.items()):
        values = prediction.get("calibration", {}).get(head)
        if values is not None and math.isfinite(float(target)):
            rows[key[0]].append(
                (
                    float(values["original"]),
                    float(values["isotonic"]),
                    float(values["prior"]),
                    float(target),
                )
            )
    for sequence_id in truth:
        rows.setdefault(sequence_id, [])
    return dict(rows)


def _paired_summary(rows: Mapping[str, Sequence[Sequence[float]]]) -> dict[str, Any]:
    sequences = sorted(rows)
    flat = [row for sequence in sequences for row in rows[sequence]]
    if not flat:
        raise ValueError("dev20 evaluation support is empty")
    array = np.asarray(flat, dtype=np.float64)
    errors = {
        "original": np.abs(array[:, 0] - array[:, 3]),
        "isotonic": np.abs(array[:, 1] - array[:, 3]),
        "prior": np.abs(array[:, 2] - array[:, 3]),
    }
    by_sequence = {sequence: np.asarray(rows[sequence], dtype=np.float64) for sequence in sequences}
    rng = np.random.default_rng(SEED)
    deltas = np.full(REPLICATES, np.nan, dtype=np.float64)
    prior_deltas = np.full(REPLICATES, np.nan, dtype=np.float64)
    for index in range(REPLICATES):
        sampled = rng.choice(sequences, len(sequences), replace=True)
        chunks = [
            by_sequence[str(sequence)] for sequence in sampled if len(by_sequence[str(sequence)])
        ]
        if chunks:
            draw = np.concatenate(chunks)
            deltas[index] = np.mean(
                np.abs(draw[:, 1] - draw[:, 3]) - np.abs(draw[:, 0] - draw[:, 3])
            )
            prior_deltas[index] = np.mean(
                np.abs(draw[:, 1] - draw[:, 3]) - np.abs(draw[:, 2] - draw[:, 3])
            )
    finite_deltas = deltas[np.isfinite(deltas)]
    finite_prior_deltas = prior_deltas[np.isfinite(prior_deltas)]
    if not len(finite_deltas) or not len(finite_prior_deltas):
        raise ValueError("all sequence bootstrap replicates are empty")
    sequence_delta = {}
    for sequence, values in by_sequence.items():
        if len(values):
            sequence_delta[sequence] = float(
                np.mean(np.abs(values[:, 1] - values[:, 3]) - np.abs(values[:, 0] - values[:, 3]))
            )
    row_delta = errors["isotonic"] - errors["original"]
    row_prior_delta = errors["isotonic"] - errors["prior"]
    signs: dict[str, Any] = {}
    for label, member in (("truth_positive", array[:, 3] > 0), ("truth_negative", array[:, 3] < 0)):
        signs[label] = {
            "denominator": int(member.sum()),
            "coverage_fraction": float(member.mean()),
            "mae_seconds": {
                name: float(value[member].mean()) if member.any() else None
                for name, value in errors.items()
            },
        }
    prediction_signs = {}
    for name, column in (("original", 0), ("isotonic", 1), ("prior", 2)):
        predicted = array[:, column]
        prediction_signs[name] = {
            "positive": int((predicted > 0).sum()),
            "negative": int((predicted < 0).sum()),
            "zero": int((predicted == 0).sum()),
            "sign_correct": int((np.sign(predicted) == np.sign(array[:, 3])).sum()),
            "truth_positive_predicted_positive": int(((array[:, 3] > 0) & (predicted > 0)).sum()),
            "truth_positive_predicted_negative": int(((array[:, 3] > 0) & (predicted < 0)).sum()),
            "truth_negative_predicted_positive": int(((array[:, 3] < 0) & (predicted > 0)).sum()),
            "truth_negative_predicted_negative": int(((array[:, 3] < 0) & (predicted < 0)).sum()),
        }
    return {
        "mae_seconds": {name: float(value.mean()) for name, value in errors.items()},
        "isotonic_minus_original": {
            "point_seconds": float(row_delta.mean()),
            "ci95_seconds": np.quantile(finite_deltas, [0.025, 0.975]).tolist(),
        },
        "isotonic_minus_prior": {
            "point_seconds": float(row_prior_delta.mean()),
            "ci95_seconds": np.quantile(finite_prior_deltas, [0.025, 0.975]).tolist(),
        },
        "denominator": len(flat),
        "sequences": len(sequences),
        "sequence_signs": {
            "improved": sum(value < 0 for value in sequence_delta.values()),
            "worsened": sum(value > 0 for value in sequence_delta.values()),
            "tied": sum(value == 0 for value in sequence_delta.values()),
            "nonempty": len(sequence_delta),
        },
        "row_signs": {
            "improved": int((row_delta < 0).sum()),
            "worsened": int((row_delta > 0).sum()),
            "tied": int((row_delta == 0).sum()),
        },
        "ttc_sign_diagnostic": {
            "truth_groups": signs,
            "prediction_signs": prediction_signs,
        },
        "bootstrap": {
            "unit": "whole_sequence",
            "replicates": REPLICATES,
            "finite_replicates": len(finite_deltas),
            "seed": SEED,
        },
    }


def score_dev20(
    predictions_path: Path,
    seal_path: Path,
    models_path: Path,
    protocol: Path,
    garl_root: Path,
    output: Path,
) -> None:
    """Verify the prediction seal, then and only then open dev20 references."""
    from operational import per_object_events as pilot

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    expected = {
        "predictions_sha256": sha256(predictions_path),
        "protocol_sha256": sha256(protocol),
        "models_sha256": sha256(models_path),
    }
    if any(seal.get(key) != value for key, value in expected.items()):
        raise ValueError("calibrated dev20 prediction seal mismatch")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    # First and only dev20 reference read in this experiment.
    truth = pilot.references(garl_root, predictions["schedule"])
    if len(truth) != 20:
        raise ValueError("evaluation requires exactly dev20")
    heads = {
        head: _paired_summary(_evaluation_rows(predictions["frames"], truth, head))
        for head in HEADS
    }
    primary = heads[PRIMARY]["isotonic_minus_original"]
    result = {
        "schema": "phase_ttc_detector_calibration_results_v1",
        "status": "COMPLETE_DEV20_HISTORICALLY_EXPOSED",
        "primary_head": PRIMARY,
        "heads": heads,
        "gate": {
            "criterion": "primary isotonic-minus-original paired sequence bootstrap CI95 upper < 0",
            "passed": bool(primary["ci95_seconds"][1] < 0),
        },
        "lineage": {
            **expected,
            "calibrated_seal_sha256": sha256(seal_path),
            "dev20_predictions_frozen_before_references": True,
            "boxes_created": False,
        },
        "population": {
            "sequences": len(truth),
            "sequence_ids": sorted(truth),
            "scored_timestamps": sum(len(values) for values in predictions["frames"].values()),
        },
        "timing_by_sequence": predictions["timing_by_sequence"],
        "claim_boundary": "pilot12-to-dev20 internal TRAIN40 transfer; not OOF or external",
    }
    save_json(output, result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "predict", "score"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--garl", type=Path, required=True)
    parser.add_argument("--pilot-predictions", type=Path)
    parser.add_argument("--pilot-seal", type=Path)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--dev20-predictions", type=Path)
    parser.add_argument("--dev20-seal", type=Path)
    parser.add_argument("--predictions-out", type=Path)
    parser.add_argument("--seal-out", type=Path)
    parser.add_argument("--results-out", type=Path)
    args = parser.parse_args()
    if args.action == "fit":
        fit_models(args.pilot_predictions, args.pilot_seal, args.garl, args.protocol, args.models)
    elif args.action == "predict":
        predict_dev20(
            args.models,
            args.dev20_predictions,
            args.dev20_seal,
            args.protocol,
            args.predictions_out,
            args.seal_out,
        )
    else:
        score_dev20(
            args.predictions_out,
            args.seal_out,
            args.models,
            args.protocol,
            args.garl,
            args.results_out,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
