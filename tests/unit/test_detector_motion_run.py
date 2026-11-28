from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from operational.detector.run_motion import merge_sequence_receipts, paired_sequence_bootstrap


def test_merge_requires_every_sequence_receipt_and_rejects_tampering(tmp_path: Path) -> None:
    receipts = tmp_path / "sequences"
    receipts.mkdir()
    prediction = receipts / "a.predictions.json"
    prediction.write_text(
        json.dumps({"sequence_id": "a", "schedule": [], "frames": {}, "timing": {}}),
        encoding="utf-8",
    )
    receipt = receipts / "a.receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "sequence_id": "a",
                "predictions_sha256": hashlib.sha256(prediction.read_bytes()).hexdigest(),
                "contract": "frozen-contract",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="missing sequence receipt"):
        merge_sequence_receipts(receipts, ("a", "b"), contract="frozen-contract")

    prediction.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="sequence prediction hash mismatch"):
        merge_sequence_receipts(receipts, ("a",), contract="frozen-contract")


def test_paired_bootstrap_is_sequence_clustered_and_deterministic() -> None:
    motion = {"a": (8, 10), "b": (4, 10), "c": (9, 10)}
    pilot = {"a": (3, 10), "b": (4, 10), "c": (5, 10)}

    first = paired_sequence_bootstrap(motion, pilot, seed=20261128, replicates=2_000)
    second = paired_sequence_bootstrap(motion, pilot, seed=20261128, replicates=2_000)

    assert first == second
    assert first["point_percentage_points"] == pytest.approx(30.0)
    assert first["unit"] == "sequence"

