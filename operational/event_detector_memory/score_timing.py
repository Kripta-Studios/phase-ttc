"""Score the exact sealed emissions produced by the event-memory timing runner."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from operational import per_object_events as pilot
from operational.detector.track_followup.run import _matched_predictions
from operational.event_detector226 import evaluate as base
from operational.event_detector_memory import run as memory
from operational.hybrid_latency.run import sha256

ROOT = Path(__file__).resolve().parents[2]


def score(measurement: Path, seal_path: Path, garl: Path, output: Path) -> dict[str, Any]:
    """Verify the blind seal, then score precisely the first timed replicate emissions."""
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    expected_seal = {
        "measurement_sha256": sha256(measurement),
        "runner_sha256": sha256(Path(__file__).with_name("timing.py")),
        "selection_sha256": sha256(Path(__file__).with_name("selection.py")),
        "protocol_sha256": sha256(
            ROOT / "docs/sota_20261121/event_detector_memory/TIMING_PROTOCOL.md"
        ),
        "references_opened": False,
    }
    mismatches = {
        key: {"sealed": seal.get(key), "current": value}
        for key, value in expected_seal.items()
        if seal.get(key) != value
    }
    if mismatches:
        raise ValueError(f"timing measurement seal mismatch: {mismatches}")
    report = json.loads(measurement.read_text(encoding="utf-8"))
    population = report["population"]
    if (
        population.get("measured_ticks_per_arm") != 160
        or population.get("references_opened") is not False
        or report.get("gt_in_inference") is not False
    ):
        raise ValueError("timing report is not the sealed 160-tick blind emitter")
    tokens_path = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json"
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    schedule = {sequence: rows[8:] for sequence, rows in tokens["calendar"].items()}
    expected_times = {
        sequence: {str(int(row[0])) for row in rows} for sequence, rows in schedule.items()
    }
    frames = report["emissions"]
    for arm in memory.ARMS:
        if set(frames[arm]) != set(expected_times) or any(
            set(frames[arm][sequence]) != expected_times[sequence]
            for sequence in expected_times
        ):
            raise ValueError(f"{arm} emission calendar differs from frozen schedule")

    truth = pilot.references(garl, schedule)
    objects = sum(len(rows) for times in truth.values() for rows in times.values())
    if objects != 226:
        raise ValueError(f"expected 226 reference objects, got {objects}")
    arms: dict[str, Any] = {}
    first_rows = report["rows"]["0"]
    for arm in memory.ARMS:
        matches = _matched_predictions(frames[arm], truth, 0.5)
        arms[arm] = {
            "objects": objects,
            "localized": len(matches),
            "valid_ttc": sum(
                prediction.get("ttc", {}).get(base.HEAD) is not None
                and math.isfinite(float(prediction["ttc"][base.HEAD]))
                and math.isfinite(float(target))
                for prediction, target in matches.values()
            ),
            "proposals": sum(int(row["proposals"]) for row in first_rows[arm]),
            "errors": base._bootstrap(base._error_rows(frames[arm], truth)),
            "persistent_false_tracks": memory._persistent_false_tracks(
                frames[arm], truth
            ),
        }
    comparisons = {
        arm: {
            "localization": memory._localization_support(
                frames[arm], frames["dual_16_16"], truth
            ),
            "valid_ttc": base._paired_support(
                frames[arm], frames["dual_16_16"], truth
            ),
        }
        for arm in memory.ARMS[1:]
    }
    corrected_vs_carry = {
        "localization": memory._localization_support(
            frames["event_corrected_previous"], frames["carry_previous"], truth
        ),
        "valid_ttc": base._paired_support(
            frames["event_corrected_previous"], frames["carry_previous"], truth
        ),
    }
    result = {
        "schema": "phase_ttc_event_memory_timed_emitter_results_v1",
        "status": "complete_exposed_development_no_selection",
        "same_emitter_as_latency": True,
        "objects": objects,
        "arms": arms,
        "comparisons_vs_dual_16_16": comparisons,
        "event_corrected_previous_vs_carry_previous": corrected_vs_carry,
        "latency": report["summary"],
        "lineage": {
            "measurement_sha256": sha256(measurement),
            "seal_sha256": sha256(seal_path),
            "scorer_sha256": sha256(Path(__file__)),
            "tokens_sha256": sha256(tokens_path),
        },
        "references_opened_only_after_seal": True,
        "claim_boundary": "dev20 development only; no Test12, reserved data, or cloud",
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
        default=ROOT / "docs/sota_20261121/event_detector_memory/TIMING_RESULTS_226.json",
    )
    args = parser.parse_args()
    result = score(args.measurement, args.seal, args.garl, args.output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
