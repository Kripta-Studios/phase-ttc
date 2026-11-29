"""Score one sealed local combined-event emitter after timing is complete."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from operational import per_object_events as pilot
from operational.detector.track_followup.run import _matched_predictions
from operational.event_detector226.evaluate import _bootstrap, _error_rows
from operational.hybrid_latency.run import sha256

ROOT = Path(__file__).resolve().parents[2]


def score(measurement: Path, seal_path: Path, garl: Path, output: Path) -> dict:
    """Verify lineage, open the 226 references once, and score the same emissions."""
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("measurement_sha256") != sha256(measurement):
        raise ValueError("combined-event measurement seal mismatch")
    report = json.loads(measurement.read_text(encoding="utf-8"))
    population = report["population"]
    if (
        report.get("execution") != "graph"
        or population.get("measured_ticks") != 160
        or len(population.get("sequence_ids", [])) != 20
        or population.get("references_opened") is not False
    ):
        raise ValueError("scoring requires the full sealed graph emitter")
    tokens_path = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json"
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    schedule = {sequence: rows[8:] for sequence, rows in tokens["calendar"].items()}
    emissions = report["emissions"]
    if set(emissions) != set(schedule) or any(
        set(emissions[sequence]) != {str(int(row[0])) for row in schedule[sequence]}
        for sequence in schedule
    ):
        raise ValueError("emitter calendar differs from frozen 160-tick schedule")
    truth = pilot.references(garl, schedule)
    objects = sum(len(values) for frames in truth.values() for values in frames.values())
    if objects != 226:
        raise ValueError(f"expected 226 reference objects, received {objects}")
    matches = _matched_predictions(emissions, truth, 0.5)
    valid = [
        (prediction, target)
        for prediction, target in matches.values()
        if prediction.get("ttc", {}).get("GEO_LEARNED") is not None
    ]
    result = {
        "schema": "phase_ttc_combined_event_local_coverage_v1",
        "status": "complete_exploratory_development_panel",
        "scientific_role": report["scientific_role"],
        "same_emitter_as_latency": True,
        "measurement_sha256": sha256(measurement),
        "seal_sha256": sha256(seal_path),
        "scorer_sha256": sha256(Path(__file__)),
        "tokens_sha256": sha256(tokens_path),
        "observations": objects,
        "localized": len(matches),
        "with_ttc": len(valid),
        "proposals": sum(int(row["proposals"]) for row in report["rows"]),
        "errors": _bootstrap(_error_rows(emissions, truth)),
        "latency": report["summary"],
        "proposal_parity_against_4090_cache": report["proposal_parity"],
        "references_opened_only_after_seal": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/sota_20261121/hybrid_latency/COMBINED_EVENT_FULL_COVERAGE.json",
    )
    args = parser.parse_args()
    print(json.dumps(score(args.measurement, args.seal, args.garl, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
