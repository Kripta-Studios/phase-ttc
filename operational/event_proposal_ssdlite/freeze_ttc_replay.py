"""Freeze the post-localization paired TTC replay without changing proposal selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(output: Path, proposal_protocol: Path, runner: Path) -> None:
    """Write the one allowed TTC replay amendment with an actual UTC timestamp."""
    if output.exists():
        raise FileExistsError("TTC replay protocol already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "phase_ttc_ssdlite_paired_ttc_replay_protocol_v1",
        "status": "frozen_after_localization_score_before_ttc_replay",
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "known_before_freeze": {
            "localization_results_226_264": True,
            "proposal_fusion_changed": False,
            "rgb_threshold_changed": False,
        },
        "proposal_protocol_sha256": _sha(proposal_protocol),
        "replay": {
            "arms": ["live_carry_boxes", "frozen_carry24_plus_rgb8_boxes"],
            "tracker": "ScalarCostTracker with operational detector TRACKER_CONFIG",
            "head": "GEO_LEARNED with frozen pilot12 isotonic calibration",
            "association_score": 1.0,
            "history": "same eight scored ticks, no historical warmup available",
            "reset": "per arm and sequence",
            "comparison": "paired replay distinct from original live carry",
            "references_during_prediction": False,
        },
        "evaluation": {
            "localization": True,
            "valid_ttc": True,
            "calibrated_mae": True,
            "paired_common_support_mae": True,
            "bootstrap_unit": "whole_sequence",
        },
        "runner_sha256": _sha(runner),
        "claim_boundary": (
            "post-localization exposed-development replay; no independent confirmation"
        ),
    }
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proposal-protocol", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    args = parser.parse_args(argv)
    freeze(args.output, args.proposal_protocol, args.runner)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
