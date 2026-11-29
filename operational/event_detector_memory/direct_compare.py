"""Post-seal direct comparison of corrected memory against uncorrected carry."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from operational import per_object_events as pilot
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_detector226 import evaluate as base
from operational.event_detector_memory.run import _localization_support


def compare(output: Path, garl: Path, destination: Path) -> None:
    """Verify the existing blind seal, then make the requested paired contrast."""
    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("predictions_sha256") != sha256_file(predictions_path):
        raise ValueError("prediction seal mismatch")
    if seal.get("references_opened") is not False:
        raise ValueError("prediction phase was not reference blind")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    schedule = {key: rows[8:] for key, rows in predictions["schedule"].items()}
    truth = pilot.references(garl, schedule)
    carry = predictions["frames"]["carry_previous"]
    corrected = predictions["frames"]["event_corrected_previous"]
    result: dict[str, Any] = {
        "schema": "phase_ttc_event_detector_memory_direct_comparison_v1",
        "panel": predictions["panel"],
        "candidate": "event_corrected_previous",
        "baseline": "carry_previous",
        "localization": _localization_support(corrected, carry, truth),
        "valid_ttc": base._paired_support(corrected, carry, truth),
        "lineage": {
            "predictions_sha256": sha256_file(predictions_path),
            "seal_sha256": sha256_file(seal_path),
            "scorer_sha256": sha256_file(Path(__file__)),
            "prediction_was_sealed_before_reference_access": True,
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_json(destination, result)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    compare(args.out, args.garl, args.destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
