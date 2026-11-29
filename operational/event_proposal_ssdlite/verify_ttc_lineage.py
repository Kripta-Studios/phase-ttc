"""Close the GEO-head lineage omitted from the sealed TTC replay result payload."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_detector226 import evaluate as base
from operational.event_proposal_ssdlite import ttc_replay


def verify(
    panel: str, source: Path, replay: Path, result: Path, output: Path
) -> dict[str, object]:
    """Verify sealed scorer/head/input/result lineage without rewriting sealed bytes."""
    protocol = json.loads(ttc_replay.PROTOCOL.read_text(encoding="utf-8"))
    runner_sha = sha256_file(Path(ttc_replay.__file__))
    if protocol.get("runner_sha256") != runner_sha:
        raise ValueError("TTC replay protocol does not bind the current scorer bytes")
    predictions = replay / "predictions.json"
    seal_path = replay / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("references_opened") is not False:
        raise ValueError("TTC replay seal does not attest closed references")
    expected = {
        "predictions_sha256": sha256_file(predictions),
        **ttc_replay._inputs(panel, source),
    }
    mismatches = {
        key: {"sealed": seal.get(key), "expected": value}
        for key, value in expected.items()
        if seal.get(key) != value
    }
    if mismatches:
        raise ValueError(f"TTC replay input lineage differs: {mismatches}")
    head = base.HeadRunner(base.HEAD, ttc_replay.ROOT, "cpu")
    if seal.get("geo_head_sha256") != head.sha256:
        raise ValueError("sealed GEO head differs from the currently resolved head")
    scored = json.loads(result.read_text(encoding="utf-8"))
    result_lineage = scored.get("lineage", {})
    if result_lineage.get("seal_sha256") != sha256_file(seal_path):
        raise ValueError("scored result does not bind the verified replay seal")
    if any(result_lineage.get(key) != value for key, value in expected.items()):
        raise ValueError("scored result input lineage differs from the verified seal")
    receipt: dict[str, object] = {
        "schema": "phase_ttc_ssdlite_ttc_replay_lineage_receipt_v1",
        "status": "pass",
        "panel": panel,
        "scorer_sha256": runner_sha,
        "protocol_sha256": sha256_file(ttc_replay.PROTOCOL),
        "predictions_sha256": expected["predictions_sha256"],
        "seal_sha256": sha256_file(seal_path),
        "result_sha256": sha256_file(result),
        "geo_head_sha256": head.sha256,
        "calibration_sha256": expected["calibration_sha256"],
        "closure": (
            "separate post-score receipt closes the result payload's omitted GEO-head "
            "field without rewriting the already sealed producer/scorer bytes"
        ),
    }
    save_json(output, receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("226", "264"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    verify(args.panel, args.source, args.replay, args.result, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
