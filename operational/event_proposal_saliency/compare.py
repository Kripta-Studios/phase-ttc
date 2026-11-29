"""Post-seal common-support comparison against the live carry baseline."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from operational import per_object_events as pilot
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_detector226 import evaluate as base
from operational.event_proposal_saliency import run


def compare(
    panel: str, cache: Path, output: Path, garl: Path, report: Path
) -> dict[str, object]:
    """Verify the frozen producer seal, then calculate paired TTC support."""
    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    expected = {"predictions_sha256": sha256_file(predictions_path), **run._inputs(panel, cache)}
    if any(seal.get(key) != value for key, value in expected.items()):
        raise ValueError("saliency producer seal differs before common-support comparison")
    candidate = json.loads(predictions_path.read_text(encoding="utf-8"))["frames"]
    baseline = json.loads(run.CARRY[panel].read_text(encoding="utf-8"))["frames"][
        "carry_previous"
    ]
    tokens = json.loads(run.TOKENS[panel].read_text(encoding="utf-8"))
    schedule = {key: rows[8:] for key, rows in tokens["calendar"].items()}
    truth = pilot.references(garl, schedule)
    result: dict[str, object] = {
        "schema": "phase_ttc_label_free_saliency_common_support_v1",
        "panel": panel,
        "candidate": "24_live_carry_plus_up_to_8_causal_event_saliency",
        "baseline": "live_carry_previous",
        "valid_ttc_common_support": base._paired_support(candidate, baseline, truth),
        "verified_producer_seal_sha256": sha256_file(seal_path),
        "comparison_sha256": sha256_file(Path(__file__)),
        "claim_boundary": "post-seal exposed-development diagnostic; no selection",
    }
    report.mkdir(parents=True, exist_ok=True)
    save_json(report / f"COMMON_SUPPORT_{panel}.json", result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("226", "264"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument(
        "--report",
        type=Path,
        default=run.ROOT / "docs/sota_20261121/event_proposal_saliency",
    )
    args = parser.parse_args(argv)
    compare(args.panel, args.cache, args.out, args.garl, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
