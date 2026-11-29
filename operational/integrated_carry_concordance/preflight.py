"""Inventory evidence for a future live carry-plus-concordance replay.

This module inspects only the sealed *offline* carry replay and the completed
natural-concordance study. Field presence is not proof of causality,
independence, coverage, or deployment readiness. No reference labels are opened
and no score is calculated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

TARGET_KEYS = frozenset(
    {
        "annotation",
        "annotations",
        "ground_truth",
        "gt_ttc",
        "target",
        "target_ttc",
        "truth",
        "truth_ttc",
    }
)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _contains_target_key(value: object) -> bool:
    if isinstance(value, Mapping):
        return any(
            str(key).lower() in TARGET_KEYS or _contains_target_key(child)
            for key, child in value.items()
        )
    if isinstance(value, list):
        return any(_contains_target_key(child) for child in value)
    return False


def _carry_rows(
    prediction: Mapping[str, Any],
) -> tuple[Mapping[str, Any], list[Mapping[str, Any]]]:
    frames = prediction.get("frames", {})
    carry = frames.get("carry_previous", {}) if isinstance(frames, Mapping) else {}
    if not isinstance(carry, Mapping):
        return {}, []
    rows = [
        row
        for sequence in carry.values()
        if isinstance(sequence, Mapping)
        for tick in sequence.values()
        if isinstance(tick, list)
        for row in tick
        if isinstance(row, Mapping)
    ]
    return carry, rows


def _offline_carry_inventory(
    prediction_path: Path, seal_path: Path
) -> tuple[dict[str, Any], list[str]]:
    prediction = _read_json(prediction_path)
    seal = _read_json(seal_path)
    carry, rows = _carry_rows(prediction)
    observations: list[str] = []
    if prediction.get("schema") != "phase_ttc_event_detector_memory_predictions_v1":
        observations.append("offline_carry_schema_is_not_the_supported_memory_replay")
    if seal.get("schema") != "phase_ttc_event_detector_memory_seal_v1":
        observations.append("offline_carry_seal_schema_is_not_supported")
    if seal.get("predictions_sha256") != _sha256(prediction_path):
        observations.append("offline_carry_prediction_seal_mismatch")
    if seal.get("references_opened") is not False:
        observations.append("offline_carry_seal_does_not_declare_references_closed")
    configuration = prediction.get("configuration", {})
    if (
        not isinstance(configuration, Mapping)
        or configuration.get("references_opened") is not False
    ):
        observations.append("offline_carry_payload_does_not_declare_references_closed")
    if not carry:
        observations.append("offline_carry_arm_missing_or_empty")
    known_target_key_observed = _contains_target_key(carry)
    if known_target_key_observed:
        observations.append("known_target_key_observed_in_offline_carry_arm")
    integrity_verified = not observations

    ttc_heads = {
        str(head)
        for row in rows
        for head in (row.get("ttc", {}) if isinstance(row.get("ttc"), Mapping) else {})
    }
    boxes_and_ids = bool(rows) and all("id" in row and "box" in row for row in rows)
    query_timestamps = bool(carry) and all(
        isinstance(sequence, Mapping)
        and all(str(timestamp).lstrip("-").isdigit() for timestamp in sequence)
        for sequence in carry.values()
    )
    emitted_clocks = bool(rows) and all(
        "capture_us" in row and "available_us" in row for row in rows
    )
    emitted_features = bool(rows) and all("clean_boost_features" in row for row in rows)
    emitted_rgb = "RGB_CONTROL" in ttc_heads
    return {
        "artifact_role": (
            "verified_sealed_offline_replay_complement_not_live_emitter_evidence"
            if integrity_verified
            else "claimed_offline_replay_complement_with_integrity_observations"
        ),
        "rows_observed": len(rows),
        "emitted": {
            "boxes_and_track_ids": boxes_and_ids,
            "query_timestamps": query_timestamps,
            "capture_and_availability_timestamps": emitted_clocks,
            "named_rgb_control_ttc": emitted_rgb,
            "ordered_clean_boost_features": emitted_features,
            "ttc_head_names": sorted(ttc_heads),
        },
        "derivable_but_not_emitted_or_parity_proven": {
            "timestamped_box_samples_available": bool(boxes_and_ids and query_timestamps),
            "reason": (
                "timestamped box samples are present, but this inventory does not prove "
                "same-track history sufficiency, sensor-clock equivalence or extractor parity "
                "with the supplied producer_boxes used by the study"
            ),
        },
        "not_certified_by_this_inventory": [
            "live emitter execution",
            "physical arrival causality",
            "row-level RGB/carry/boost join coverage",
            "independence of any future evaluation population",
        ],
        "known_target_key_scan": {
            "observed": known_target_key_observed,
            "scope": "heuristic key-name scan only; not proof that the JSON is label-free",
        },
    }, observations


def assess_replay_evidence(
    *,
    predictions: Path,
    prediction_seal: Path,
    concordance_protocol: Path,
    concordance_receipt: Path,
) -> dict[str, Any]:
    """Inventory present and absent integration evidence without admission."""
    carry, observations = _offline_carry_inventory(predictions, prediction_seal)
    protocol = _read_json(concordance_protocol)
    receipt = _read_json(concordance_receipt)
    folds = receipt.get("folds", {})
    fold_ids = sorted(map(str, folds)) if isinstance(folds, Mapping) else []
    concordance_observations: list[str] = []
    if protocol.get("schema") != "phase_ttc_dev32_natural_concordance_protocol_v1":
        concordance_observations.append("natural_concordance_protocol_schema_unexpected")
    if receipt.get("schema") != "phase_ttc_dev32_natural_concordance_execution_receipt_v1":
        concordance_observations.append("natural_concordance_receipt_schema_unexpected")
    if fold_ids != ["0", "1", "2", "3", "4"]:
        concordance_observations.append("natural_concordance_fold_set_not_exactly_0_through_4")
    declared = receipt.get("pre_v_declared_seals", {})
    if not isinstance(declared, Mapping) or declared.get("protocol_sha256") != _sha256(
        concordance_protocol
    ):
        concordance_observations.append("natural_concordance_protocol_receipt_link_mismatch")
    concordance_identity_verified = not concordance_observations
    return {
        "schema": "phase_ttc_integrated_carry_concordance_evidence_inventory_v1",
        "status": "INSUFFICIENT_EVIDENCE_FOR_LIVE_INTEGRATED_REPLAY",
        "scope": "offline_artifact_inventory_without_external_reference_sources",
        "external_actions_performed": 0,
        "external_reference_sources_opened": 0,
        "scoring_performed": 0,
        "inputs": {
            "predictions_sha256": _sha256(predictions),
            "prediction_seal_sha256": _sha256(prediction_seal),
            "concordance_protocol_sha256": _sha256(concordance_protocol),
            "concordance_receipt_sha256": _sha256(concordance_receipt),
        },
        "offline_carry_complement": carry,
        "natural_concordance_study": {
            "protocol_status": protocol.get("status"),
            "execution_status": receipt.get("status"),
            "fold_artifact_ids": fold_ids,
            "observed_scope": (
                "five strict dev32 OOF folds driven by supplied producer_boxes; useful "
                "evidence for the frozen rule, not a carried-box adapter or a runtime "
                "choice for an arbitrary new query"
                if concordance_identity_verified
                else "not attributed because protocol/receipt identity checks failed"
            ),
            "adaptation_forbidden": protocol.get("adaptation_forbidden"),
            "integrity_observations": concordance_observations,
        },
        "integrity_observations": observations,
        "missing_or_unproven": [
            "live emitter receipt with capture_us and available_us per observation",
            "named RGB control prediction for every carried-track query",
            "materialized ten-feature clean-boost vector or extractor-parity proof per query",
            "same-track causal-history sufficiency for the geometry extractor",
            "tested adapter from live carried-box history to the producer_boxes contract",
            "sealed row identity joining carry, RGB and boost before reference access",
            "one frozen concordance runtime identity applicable to the intended new population",
            "live integrated replay predictions sealed before truth access",
        ],
        "conclusion": (
            "Do not score or claim an integrated result from these artifacts. Capture the "
            "missing live, row-aligned signals under a separately frozen evaluation plan. "
            "This inventory neither selects a population nor requires a particular refit."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--prediction-seal", type=Path, required=True)
    parser.add_argument("--concordance-protocol", type=Path, required=True)
    parser.add_argument("--concordance-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = assess_replay_evidence(
        predictions=args.predictions,
        prediction_seal=args.prediction_seal,
        concordance_protocol=args.concordance_protocol,
        concordance_receipt=args.concordance_receipt,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps({"status": result["status"], "missing": result["missing_or_unproven"]}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
