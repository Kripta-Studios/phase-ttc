"""Run the frozen eight-tick paired tracker/GEO TTC replay, then score it."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from e_jepa_ttc.detection.causal_tracker import DetectionObservation
from operational import per_object_events as pilot
from operational.detector.track_followup.run import TRACKER_CONFIG, _matched_predictions
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_detector226 import evaluate as base
from operational.event_detector226.fast_tracker import ScalarCostTracker
from operational.event_proposal_ssdlite import run as proposals

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/sota_20261121/event_proposal_ssdlite/TTC_REPLAY_PROTOCOL.json"


def _observations(rows: Sequence[Mapping[str, Any]]) -> list[DetectionObservation]:
    return [
        DetectionObservation(
            detection_id=str(index),
            class_name="object",
            score=1.0,
            event_square=tuple(map(float, row["box"])),
        )
        for index, row in enumerate(rows)
    ]


def _inputs(panel: str, source: Path) -> dict[str, str]:
    return {
        "protocol_sha256": sha256_file(PROTOCOL),
        "runner_sha256": sha256_file(Path(__file__)),
        "proposal_predictions_sha256": sha256_file(source / "predictions.json"),
        "proposal_seal_sha256": sha256_file(source / "seal.json"),
        "carry_predictions_sha256": sha256_file(proposals.CARRY[panel]),
        "tokens_sha256": sha256_file(proposals.TOKENS[panel]),
        "calibration_sha256": sha256_file(base.MODELS),
    }


def predict(panel: str, source: Path, output: Path) -> None:
    """Replay both arms through independent identical tracker/head states and seal."""
    if output.exists():
        raise FileExistsError("choose a new TTC replay directory")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen_after_localization_score_before_ttc_replay":
        raise ValueError("TTC replay protocol is not frozen")
    source_seal = json.loads((source / "seal.json").read_text(encoding="utf-8"))
    if (
        source_seal.get("references_opened") is not False
        or source_seal.get("predictions_sha256")
        != sha256_file(source / "predictions.json")
    ):
        raise ValueError("proposal source seal is not closed and intact")
    candidate = json.loads((source / "predictions.json").read_text(encoding="utf-8"))[
        "frames"
    ]
    baseline = json.loads(proposals.CARRY[panel].read_text(encoding="utf-8"))["frames"][
        "carry_previous"
    ]
    calibration = json.loads(base.MODELS.read_text(encoding="utf-8"))["models"][base.HEAD]
    head = base.HeadRunner(base.HEAD, ROOT, "cpu")
    result: dict[str, dict[str, Any]] = {"baseline": {}, "candidate": {}}
    for sequence in sorted(candidate):
        trackers = {
            "baseline": ScalarCostTracker(**TRACKER_CONFIG),
            "candidate": ScalarCostTracker(**TRACKER_CONFIG),
        }
        histories: dict[str, dict[str, Any]] = {"baseline": {}, "candidate": {}}
        result["baseline"][sequence] = {}
        result["candidate"][sequence] = {}
        for timestamp in sorted(candidate[sequence], key=int):
            arms = {
                "baseline": baseline[sequence][timestamp],
                "candidate": candidate[sequence][timestamp],
            }
            for arm, rows in arms.items():
                assignments = trackers[arm].update(
                    int(timestamp), _observations(rows)
                ).assignments
                result[arm][sequence][timestamp] = base._emit(
                    assignments,
                    histories[arm],
                    int(timestamp),
                    head,
                    calibration,
                )
    output.mkdir(parents=True)
    prediction_path = output / "predictions.json"
    save_json(
        prediction_path,
        {
            "schema": "phase_ttc_ssdlite_paired_ttc_replay_predictions_v1",
            "panel": panel,
            "frames": result,
            "head": base.HEAD,
            "tracker": TRACKER_CONFIG,
            "association_score": 1.0,
            "history_ticks": 8,
            "historical_warmup": False,
            "references_opened": False,
        },
    )
    save_json(
        output / "seal.json",
        {
            "schema": "phase_ttc_ssdlite_paired_ttc_replay_seal_v1",
            "panel": panel,
            "predictions_sha256": sha256_file(prediction_path),
            **_inputs(panel, source),
            "geo_head_sha256": head.sha256,
            "references_opened": False,
        },
    )


def _arm(frames: Mapping[str, Any], truth: Mapping[str, Any]) -> dict[str, Any]:
    matches = _matched_predictions(frames, truth, 0.5)
    valid = {
        key: value
        for key, value in matches.items()
        if value[0].get("ttc", {}).get(base.HEAD) is not None
        and math.isfinite(float(value[0]["ttc"][base.HEAD]))
    }
    return {
        "localized": len(matches),
        "valid_ttc": len(valid),
        "errors": base._bootstrap(base._error_rows(frames, truth)),
    }


def score(panel: str, source: Path, output: Path, garl: Path, report: Path) -> None:
    """Verify the replay seal, then score exposed development references."""
    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("references_opened") is not False:
        raise ValueError("TTC replay seal does not attest closed references")
    expected = {"predictions_sha256": sha256_file(predictions_path), **_inputs(panel, source)}
    if any(seal.get(key) != value for key, value in expected.items()):
        raise ValueError("TTC replay seal mismatch")
    payload = json.loads(predictions_path.read_text(encoding="utf-8"))
    tokens = json.loads(proposals.TOKENS[panel].read_text(encoding="utf-8"))
    truth = pilot.references(garl, {key: rows[8:] for key, rows in tokens["calendar"].items()})
    frames = payload["frames"]
    result = {
        "schema": "phase_ttc_ssdlite_paired_ttc_replay_results_v1",
        "status": "complete_post_localization_exposed_development_replay",
        "panel": panel,
        "arms": {name: _arm(values, truth) for name, values in frames.items()},
        "candidate_vs_baseline_valid_ttc": base._paired_support(
            frames["candidate"], frames["baseline"], truth
        ),
        "lineage": {"seal_sha256": sha256_file(seal_path), **expected},
        "claim_boundary": (
            "paired eight-tick replay without historical warmup; localization was known "
            "before replay freeze; distinct from original live carry"
        ),
    }
    report.mkdir(parents=True, exist_ok=True)
    save_json(report / f"TTC_REPLAY_RESULTS_{panel}.json", result)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--panel", choices=("226", "264"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument("--report", type=Path, default=proposals.DOCS)
    args = parser.parse_args(argv)
    if args.action == "predict":
        predict(args.panel, args.source, args.out)
    else:
        score(args.panel, args.source, args.out, args.garl, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
