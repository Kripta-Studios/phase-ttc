"""Seal the exact filtered reference loader before any dev20 reference access."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from operational.detector.track_followup_dev20.run import ROOT, save_json, sha256_file

ASSOCIATION = (
    ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/association/predictions.json"
)
ASSOCIATION_SEAL = ASSOCIATION.with_name("seal.json")
LOADER = ROOT / "operational/per_object_events.py"
SCORER = ROOT / "operational/detector/track_followup_dev20/run.py"
PROTOCOL = ROOT / "docs/sota_20261121/detector/track_followup_dev20/PROTOCOL.md"


def seal_reference_gate(output: Path) -> dict[str, object]:
    """Bind the sealed predictions and exact loader/scorer bytes before scoring."""
    association_seal = json.loads(ASSOCIATION_SEAL.read_text(encoding="utf-8"))
    prediction_sha = sha256_file(ASSOCIATION)
    if association_seal.get("predictions_sha256") != prediction_sha:
        raise ValueError("association prediction seal mismatch")
    payload: dict[str, object] = {
        "artifact_type": "phase_ttc_track_followup_dev20_reference_gate_v1",
        "association_predictions_sha256": prediction_sha,
        "association_seal_sha256": sha256_file(ASSOCIATION_SEAL),
        "filtered_reference_loader_sha256": sha256_file(LOADER),
        "scorer_sha256": sha256_file(SCORER),
        "protocol_sha256": sha256_file(PROTOCOL),
        "filter_contract": (
            "DNF sequence_id==id AND timestamp_us in exact_sequence_ticks; "
            "post-scan exact pair mask; TTC parquet filtered by selected sample_token"
        ),
        "labels_opened": False,
    }
    save_json(output, payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Write the pre-reference gate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    seal_reference_gate(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
