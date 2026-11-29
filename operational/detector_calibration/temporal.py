"""Apply the frozen TTC calibrators to the final non-overlapping dev20 time panel."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from operational.detector_calibration.run import (
    HEADS,
    PRIMARY,
    _evaluation_rows,
    _paired_summary,
    predict_dev20,
    save_json,
    sha256,
)

EXPECTED_MODELS_SHA256 = "9d201f9e23fbf49cafb3bab8aa450b8f3917076022049d3357ec985ab7e0dcde"


def _calendar_instants(value: dict[str, Any]) -> dict[str, set[int]]:
    schedule = value["schedule"] if "schedule" in value else value["calendar"]
    return {str(sequence): {int(row[0]) for row in rows} for sequence, rows in schedule.items()}


def validate_nonoverlap(first_calendar: Path, temporal_predictions: Path) -> None:
    """Require the same identities and zero timestamp overlap with the first dev20 panel."""
    first = _calendar_instants(json.loads(first_calendar.read_text(encoding="utf-8")))
    second = _calendar_instants(json.loads(temporal_predictions.read_text(encoding="utf-8")))
    if set(first) != set(second) or len(first) != 20:
        raise ValueError("temporal panel identities differ from first dev20")
    overlap = {sequence: first[sequence] & second[sequence] for sequence in first}
    if any(overlap.values()):
        raise ValueError("temporal follow-up overlaps the first panel")


def predict(
    models: Path,
    protocol: Path,
    first_calendar: Path,
    upstream_predictions: Path,
    upstream_seal: Path,
    output: Path,
    seal_output: Path,
) -> None:
    """Validate the new calendar and apply the exact persisted model bytes label-blind."""
    if sha256(models) != EXPECTED_MODELS_SHA256:
        raise ValueError("persisted model bytes changed")
    validate_nonoverlap(first_calendar, upstream_predictions)
    predict_dev20(
        models,
        upstream_predictions,
        upstream_seal,
        protocol,
        output,
        seal_output,
    )
    seal = json.loads(seal_output.read_text(encoding="utf-8"))
    seal.update(
        {
            "schema": "phase_ttc_detector_calibration_temporal_seal_v1",
            "first_calendar_sha256": sha256(first_calendar),
            "temporal_nonoverlap_verified": True,
            "models_exact_expected_hash": True,
        }
    )
    save_json(seal_output, seal)


def score(
    models: Path,
    protocol: Path,
    first_calendar: Path,
    predictions_path: Path,
    seal_path: Path,
    garl_root: Path,
    output: Path,
) -> None:
    """Verify every frozen dependency, then open the temporal targets once and score."""
    from operational import per_object_events as pilot

    if sha256(models) != EXPECTED_MODELS_SHA256:
        raise ValueError("persisted model bytes changed")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    checks = {
        "predictions_sha256": sha256(predictions_path),
        "protocol_sha256": sha256(protocol),
        "models_sha256": EXPECTED_MODELS_SHA256,
        "first_calendar_sha256": sha256(first_calendar),
    }
    if any(seal.get(key) != value for key, value in checks.items()):
        raise ValueError("temporal calibrated prediction seal mismatch")
    if seal.get("temporal_nonoverlap_verified") is not True:
        raise ValueError("temporal non-overlap was not sealed")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    validate_nonoverlap(first_calendar, predictions_path)
    # First target read for this final temporal panel.
    truth = pilot.references(garl_root, predictions["schedule"])
    if len(truth) != 20:
        raise ValueError("temporal evaluation requires the same dev20 identities")
    rows = {head: _evaluation_rows(predictions["frames"], truth, head) for head in HEADS}
    summaries = {head: _paired_summary(rows[head]) for head in HEADS}
    per_sequence_counts = {
        head: {sequence: len(values) for sequence, values in rows[head].items()} for head in HEADS
    }
    primary = summaries[PRIMARY]
    same_coverage = all(primary["denominator"] == summaries[head]["denominator"] for head in HEADS)
    versus_original = primary["isotonic_minus_original"]["ci95_seconds"]
    versus_prior = primary["isotonic_minus_prior"]["ci95_seconds"]
    result = {
        "schema": "phase_ttc_detector_calibration_temporal_results_v1",
        "status": "COMPLETE_IDENTITY_EXPOSED_TEMPORAL_FOLLOWUP",
        "primary_head": PRIMARY,
        "heads": summaries,
        "per_sequence_denominators": per_sequence_counts,
        "gate": {
            "same_coverage": same_coverage,
            "isotonic_vs_original_ci95_upper_below_zero": versus_original[1] < 0,
            "isotonic_vs_prior_ci95_upper_below_zero": versus_prior[1] < 0,
            "passed": bool(same_coverage and versus_original[1] < 0 and versus_prior[1] < 0),
        },
        "population": {
            "sequences": len(truth),
            "sequence_ids": sorted(truth),
            "scored_timestamps": sum(len(values) for values in predictions["frames"].values()),
            "temporal_overlap_with_first_panel": 0,
        },
        "lineage": {
            **checks,
            "seal_sha256": sha256(seal_path),
            "models_modified_or_refit": False,
            "predictions_sealed_before_targets": True,
            "boxes_created": False,
        },
        "timing_by_sequence": predictions["timing_by_sequence"],
        "claim_boundary": "temporally new, identity-exposed follow-up within the same dev20 runs",
    }
    save_json(output, result)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--first-calendar", type=Path, required=True)
    parser.add_argument("--upstream-predictions", type=Path)
    parser.add_argument("--upstream-seal", type=Path)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--garl", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.action == "predict":
        predict(
            args.models,
            args.protocol,
            args.first_calendar,
            args.upstream_predictions,
            args.upstream_seal,
            args.predictions,
            args.seal,
        )
    else:
        score(
            args.models,
            args.protocol,
            args.first_calendar,
            args.predictions,
            args.seal,
            args.garl,
            args.results,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
