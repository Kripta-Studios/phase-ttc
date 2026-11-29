"""Tests for the conservative integrated-replay evidence inventory."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from operational.integrated_carry_concordance.preflight import assess_replay_evidence


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixtures(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    predictions = tmp_path / "predictions.json"
    seal = tmp_path / "seal.json"
    protocol = tmp_path / "protocol.json"
    receipt = tmp_path / "receipt.json"
    payload = {
        "schema": "phase_ttc_event_detector_memory_predictions_v1",
        "configuration": {"references_opened": False},
        "frames": {
            "carry_previous": {
                "sequence": {"110": [{"id": "track-1", "box": [1, 2, 20, 30], "ttc": {"GEO": 2.0}}]}
            }
        },
    }
    _write(predictions, payload)
    _write(
        seal,
        {
            "schema": "phase_ttc_event_detector_memory_seal_v1",
            "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
            "references_opened": False,
        },
    )
    _write(
        protocol,
        {
            "schema": "phase_ttc_dev32_natural_concordance_protocol_v1",
            "status": "FROZEN",
            "adaptation_forbidden": "no changes",
        },
    )
    _write(
        receipt,
        {
            "schema": "phase_ttc_dev32_natural_concordance_execution_receipt_v1",
            "status": "COMPLETE",
            "folds": {str(index): {} for index in range(5)},
            "pre_v_declared_seals": {
                "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest()
            },
        },
    )
    return predictions, seal, protocol, receipt


def _assess(paths: tuple[Path, Path, Path, Path]) -> dict[str, Any]:
    return assess_replay_evidence(
        predictions=paths[0],
        prediction_seal=paths[1],
        concordance_protocol=paths[2],
        concordance_receipt=paths[3],
    )


def test_inventory_never_promotes_field_presence_to_readiness(tmp_path: Path) -> None:
    result = _assess(_fixtures(tmp_path))
    assert result["status"] == "INSUFFICIENT_EVIDENCE_FOR_LIVE_INTEGRATED_REPLAY"
    assert result["external_reference_sources_opened"] == 0
    assert result["scoring_performed"] == 0
    carry = result["offline_carry_complement"]
    assert carry["emitted"]["boxes_and_track_ids"]
    assert carry["derivable_but_not_emitted_or_parity_proven"]["timestamped_box_samples_available"]
    assert not carry["emitted"]["named_rgb_control_ttc"]


def test_emitted_signals_still_do_not_certify_readiness(tmp_path: Path) -> None:
    paths = _fixtures(tmp_path)
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    row = payload["frames"]["carry_previous"]["sequence"]["110"][0]
    row.update(
        capture_us=100, available_us=105, clean_boost_features=[0.0] * 10, ttc={"RGB_CONTROL": 2.0}
    )
    _write(paths[0], payload)
    seal = json.loads(paths[1].read_text(encoding="utf-8"))
    seal["predictions_sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    _write(paths[1], seal)
    result = _assess(paths)
    emitted = result["offline_carry_complement"]["emitted"]
    assert emitted["capture_and_availability_timestamps"]
    assert emitted["named_rgb_control_ttc"]
    assert emitted["ordered_clean_boost_features"]
    assert result["status"] == "INSUFFICIENT_EVIDENCE_FOR_LIVE_INTEGRATED_REPLAY"


def test_target_material_is_reported_without_scoring(tmp_path: Path) -> None:
    paths = _fixtures(tmp_path)
    payload = json.loads(paths[0].read_text(encoding="utf-8"))
    payload["frames"]["carry_previous"]["sequence"]["110"][0]["truth_ttc"] = 1.5
    _write(paths[0], payload)
    seal = json.loads(paths[1].read_text(encoding="utf-8"))
    seal["predictions_sha256"] = hashlib.sha256(paths[0].read_bytes()).hexdigest()
    _write(paths[1], seal)
    result = _assess(paths)
    assert "known_target_key_observed_in_offline_carry_arm" in result["integrity_observations"]
    assert result["offline_carry_complement"]["known_target_key_scan"]["observed"]
