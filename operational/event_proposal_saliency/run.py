"""Produce, seal, then score the frozen label-free event-saliency proposal arm."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from operational import per_object_events as pilot
from operational.detector.track_followup.run import _matched_predictions
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_proposal_saliency.cache import SCHEMA as CACHE_SCHEMA
from operational.event_proposal_saliency.selection import mixed_proposals

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/sota_20261121/event_proposal_saliency/PROTOCOL_V2.json"
TOKENS = {
    "226": ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json",
    "264": ROOT
    / "artifacts/sota_20261121/detector/track_followup_dev20_temporal/tokens.json",
}
CARRY = {
    "226": ROOT
    / "artifacts/sota_20261121/event_detector_memory/panel226_blind/predictions.json",
    "264": ROOT
    / "artifacts/sota_20261121/event_detector_memory/panel264_blind/predictions.json",
}
EXPECTED_OBJECTS = {"226": 226, "264": 264}


def _inputs(panel: str, cache: Path) -> dict[str, Any]:
    tokens = json.loads(TOKENS[panel].read_text(encoding="utf-8"))
    receipt_path = cache / "receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("schema") != CACHE_SCHEMA or receipt.get("labels_opened") is not False:
        raise ValueError("cache is not a declared physically label-free raster cache")
    if receipt.get("tokens_sha256") != sha256_file(TOKENS[panel]):
        raise ValueError("label-free cache receipt calendar differs")
    if receipt.get("extractor_sha256") != sha256_file(
        Path(__file__).with_name("cache.py")
    ):
        raise ValueError("label-free cache extractor bytes differ")
    return {
        "protocol_sha256": sha256_file(PROTOCOL),
        "runner_sha256": sha256_file(Path(__file__)),
        "selection_sha256": sha256_file(Path(__file__).with_name("selection.py")),
        "tokens_sha256": sha256_file(TOKENS[panel]),
        "carry_predictions_sha256": sha256_file(CARRY[panel]),
        "cache_receipt_sha256": sha256_file(receipt_path),
        "cache_extractor_sha256": sha256_file(Path(__file__).with_name("cache.py")),
        "cache_npz_sha256": {
            f"{sequence}.npz": sha256_file(cache / f"{sequence}.npz")
            for sequence in tokens["sequence_ids"]
        },
    }


def _validated_cache_clip(
    cache: Path, sequence: str, calendar: list[int]
) -> tuple[np.ndarray, list[int]]:
    path = cache / f"{sequence}.npz"
    with np.load(path) as values:
        if set(values.files) != {"images", "times", "ends"}:
            raise ValueError(f"label-free member contract differs for {sequence}")
        images = values["images"]
        times_array = values["times"]
        ends = values["ends"]
    if images.shape != (len(calendar), 2, 180, 320) or images.dtype != np.uint8:
        raise ValueError(f"raster shape/dtype contract differs for {sequence}")
    if times_array.shape != (len(calendar),) or times_array.dtype != np.int64:
        raise ValueError(f"camera-clock contract differs for {sequence}")
    if ends.shape != (len(calendar),) or ends.dtype != np.int64:
        raise ValueError(f"event-clock contract differs for {sequence}")
    times = list(map(int, times_array))
    if times != calendar:
        raise ValueError(f"cache calendar mismatch for {sequence}")
    if np.any(np.diff(times_array) <= 0) or np.any(np.diff(ends) <= 0):
        raise ValueError(f"camera/event clock is not strictly increasing for {sequence}")
    if np.any(ends < 0):
        raise ValueError(f"negative event clock for {sequence}")
    return images, times


def predict(panel: str, cache: Path, output: Path) -> None:
    """Create and seal proposals without loading any reference annotation."""
    if output.exists():
        raise FileExistsError("choose a new saliency-proposal prediction directory")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("status") != "frozen_after_v1_score_for_lineage_reproduction":
        raise ValueError("lineage-reproduction protocol is not frozen")
    tokens = json.loads(TOKENS[panel].read_text(encoding="utf-8"))
    if tokens.get("reserved_overlap", []) != []:
        raise ValueError("reserved sequence reached proposal experiment")
    carry_payload = json.loads(CARRY[panel].read_text(encoding="utf-8"))
    carry_frames = carry_payload["frames"]["carry_previous"]
    frames: dict[str, dict[str, Any]] = {}
    counts = {"carry_retained": 0, "saliency_added": 0, "total": 0}
    for sequence in tokens["sequence_ids"]:
        calendar = [int(row[0]) for row in tokens["calendar"][sequence]]
        images, times = _validated_cache_clip(cache, sequence, calendar)
        frames[sequence] = {}
        for step, (timestamp, raster) in enumerate(zip(times, images, strict=True)):
            if step < 8:
                continue
            carry = carry_frames[sequence][str(timestamp)]
            mixed = mixed_proposals(carry, raster)
            carry_count = sum(row.get("source") != "causal_event_saliency" for row in mixed)
            counts["carry_retained"] += carry_count
            counts["saliency_added"] += len(mixed) - carry_count
            counts["total"] += len(mixed)
            frames[sequence][str(timestamp)] = mixed
    output.mkdir(parents=True)
    predictions = output / "predictions.json"
    save_json(
        predictions,
        {
            "schema": "phase_ttc_label_free_saliency_proposals_v1",
            "panel": panel,
            "frames": frames,
            "proposal_counts": counts,
            "configuration": protocol["configuration"],
            "references_opened": False,
        },
    )
    save_json(
        output / "seal.json",
        {
            "schema": "phase_ttc_label_free_saliency_seal_v1",
            "panel": panel,
            "predictions_sha256": sha256_file(predictions),
            **_inputs(panel, cache),
            "references_opened": False,
        },
    )


def _support(
    candidate: Mapping[str, Any], baseline: Mapping[str, Any], truth: Mapping[str, Any]
) -> dict[str, Any]:
    candidate_matches = _matched_predictions(candidate, truth, 0.5)
    baseline_matches = _matched_predictions(baseline, truth, 0.5)
    candidate_keys, baseline_keys = set(candidate_matches), set(baseline_matches)
    return {
        "candidate_localized": len(candidate_keys),
        "baseline_localized": len(baseline_keys),
        "common": len(candidate_keys & baseline_keys),
        "gained": len(candidate_keys - baseline_keys),
        "lost": len(baseline_keys - candidate_keys),
        "candidate_unlocalized": sum(
            len(rows) for times in truth.values() for rows in times.values()
        )
        - len(candidate_keys),
    }


def score(panel: str, cache: Path, output: Path, garl: Path, report: Path) -> None:
    """Verify the pre-reference seal, then evaluate exposed development references."""
    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    expected = {"predictions_sha256": sha256_file(predictions_path), **_inputs(panel, cache)}
    mismatches = {
        key: {"sealed": seal.get(key), "current": value}
        for key, value in expected.items()
        if seal.get(key) != value
    }
    if mismatches:
        raise ValueError(f"saliency proposal seal mismatch: {mismatches}")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    baseline_payload = json.loads(CARRY[panel].read_text(encoding="utf-8"))
    baseline = baseline_payload["frames"]["carry_previous"]
    tokens = json.loads(TOKENS[panel].read_text(encoding="utf-8"))
    schedule = {key: rows[8:] for key, rows in tokens["calendar"].items()}
    truth = pilot.references(garl, schedule)
    objects = sum(len(rows) for times in truth.values() for rows in times.values())
    if objects != EXPECTED_OBJECTS[panel]:
        raise ValueError(f"expected {EXPECTED_OBJECTS[panel]} objects, got {objects}")
    support = _support(predictions["frames"], baseline, truth)
    result = {
        "schema": "phase_ttc_label_free_saliency_results_v1",
        "status": "complete_exposed_development_no_selection",
        "panel": panel,
        "objects": objects,
        "budget": 32,
        "proposal_counts": predictions["proposal_counts"],
        "localization_vs_live_carry": support,
        "lineage": {"seal_sha256": sha256_file(seal_path), **expected},
        "claim_boundary": (
            "train/dev exposed only; no Test12, reserve, cloud, or reference-tuned "
            "proposal parameters"
        ),
    }
    report.mkdir(parents=True, exist_ok=True)
    save_json(report / f"RESULTS_{panel}.json", result)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--panel", choices=("226", "264"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "docs/sota_20261121/event_proposal_saliency",
    )
    args = parser.parse_args(argv)
    if args.action == "predict":
        predict(args.panel, args.cache, args.out)
    else:
        score(args.panel, args.cache, args.out, args.garl, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
