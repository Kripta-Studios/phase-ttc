from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from operational.detector import run_learned_control as learned


def _prediction(index: int) -> dict[str, object]:
    return {
        "class_name": "car",
        "translation_m": [float(index % 3), 0.0, 20.0 + index / 10],
        "size_lwh_m": [4.0, 2.0, 1.5],
        "yaw_rad": 0.0,
        "score": 1.0 - index / 100,
    }


def test_select_projected_is_confidence_ranked_and_top32() -> None:
    intrinsic = np.asarray([[100.0, 0.0, 320.0], [0.0, 100.0, 240.0], [0.0, 0.0, 1.0]])
    selected = learned.select_projected(
        [_prediction(index) for index in reversed(range(40))], intrinsic, np.eye(4)
    )
    assert len(selected) == 32
    assert [item[0]["score"] for item in selected] == sorted(
        [item[0]["score"] for item in selected], reverse=True
    )


def test_contract_changes_when_protocol_changes(tmp_path: Path, monkeypatch) -> None:
    protocol = tmp_path / "PROTOCOL.md"
    protocol.write_text("first", encoding="utf-8")
    monkeypatch.setattr(learned, "PROTOCOL", protocol)
    # The run artifacts are not versioned; the contract only needs readable stand-ins.
    inference = tmp_path / "inference.json"
    inference.write_text('{"inference_source_sha256": "source"}', encoding="utf-8")
    monkeypatch.setattr(learned, "INFERENCE", inference)
    tokens = tmp_path / "tokens.json"
    tokens.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(learned, "TOKENS", tokens)
    heads = {name: SimpleNamespace(sha256=name) for name in learned.ARMS}
    first = learned._contract(heads)
    protocol.write_text("changed", encoding="utf-8")
    second = learned._contract(heads)
    assert first["protocol_sha256"] != second["protocol_sha256"]
