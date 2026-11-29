from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from operational.scale_consistency.data import load_dev_rows
from operational.scale_consistency.experiment import _unicode
from operational.scale_consistency.features import jitter_boxes, normalize_history_boxes
from operational.scale_consistency.inverse import _quality_gate, estimate_inverse
from operational.scale_consistency.metrics import assigned_folds, simultaneous_bootstrap


def test_load_dev_rows_pushes_filter_before_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    partition = tmp_path / "partition.json"
    partition.write_text(
        json.dumps({"development_sequence_ids": ["a", "b"], "sealed_sequence_ids": ["z"]}),
        encoding="utf-8",
    )
    calls: list[dict] = []

    def fake_read(path, **kwargs):
        calls.append(kwargs)
        return pd.DataFrame(
            {"sequence_id": ["a", "b"], "sample_token": ["ta", "tb"], "ttc": [1.0, 2.0]}
        )

    monkeypatch.setattr(pd, "read_parquet", fake_read)
    frame = load_dev_rows(tmp_path, partition, targets=True)
    assert frame["sample_token"].tolist() == ["ta", "tb"]
    assert calls and calls[0]["filters"] == [("sequence_id", "in", ["a", "b"])]
    assert "ttc" in calls[0]["columns"]


def test_load_dev_rows_rejects_sealed_even_if_backend_violates_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    partition = tmp_path / "partition.json"
    partition.write_text(
        json.dumps({"development_sequence_ids": ["a"], "sealed_sequence_ids": ["z"]}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        pd,
        "read_parquet",
        lambda *args, **kwargs: pd.DataFrame(
            {"sequence_id": ["z"], "sample_token": ["tz"], "ttc": [1.0]}
        ),
    )
    with pytest.raises(ValueError, match="outside dev32"):
        load_dev_rows(tmp_path, partition, targets=True)


def test_jitter_is_keyed_per_physical_frame_and_target_independent() -> None:
    boxes = np.asarray([[10.0, 20.0, 30.0, 60.0], [10.0, 20.0, 30.0, 60.0]])
    keys = [("s", "t", 100), ("s", "t", 100)]
    first = jitter_boxes(boxes, keys, seed=20261129)
    second = jitter_boxes(boxes, keys, seed=20261129)
    assert np.array_equal(first, second)
    assert np.array_equal(first[0], first[1])
    assert not np.array_equal(first, boxes)


def test_arrow_object_history_boxes_are_normalized() -> None:
    boxes = np.empty(2, dtype=object)
    boxes[0] = np.asarray([579, 433, 1029, 719], dtype=np.int64)
    boxes[1] = np.asarray([580, 443, 1006, 719], dtype=np.int64)
    normalized = normalize_history_boxes(boxes)
    assert normalized.dtype == np.float64
    assert normalized.shape == (2, 4)
    assert normalized[1].tolist() == [580.0, 443.0, 1006.0, 719.0]


def test_sealed_identifiers_are_pickle_free_unicode(tmp_path: Path) -> None:
    path = tmp_path / "identifiers.npz"
    np.savez_compressed(path, sample_token=_unicode(["a", "b"]), sequence_id=_unicode(["s", "t"]))
    with np.load(path, allow_pickle=False) as archive:
        assert archive["sample_token"].dtype.kind == "U"
        assert archive["sequence_id"].tolist() == ["s", "t"]


def test_inverse_recovers_constant_approach_and_rejects_future() -> None:
    # size(t)=100/(2-t), hence TTC at query t=0 is 2 s.
    times = np.asarray([-0.6, -0.4, -0.2, 0.0, 0.2])
    size = 100.0 / (2.0 - times)
    boxes = np.stack((-size / 2 + 640, -size / 2 + 360, size / 2 + 640, size / 2 + 360), 1)
    estimate = estimate_inverse(times, boxes, query_s=0.0)
    assert estimate.valid
    assert estimate.frames == 4
    assert estimate.ttc_seconds == pytest.approx(2.0, rel=0.04)
    assert 0.0 <= estimate.gate <= 0.75


def test_inverse_is_robust_to_one_historical_outlier() -> None:
    times = np.asarray([-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0])
    size = 100.0 / (2.0 - times)
    size[2] *= 1.8
    boxes = np.stack((-size / 2 + 640, -size / 2 + 360, size / 2 + 640, size / 2 + 360), 1)
    estimate = estimate_inverse(times, boxes, query_s=0.0)
    assert estimate.valid
    assert estimate.ttc_seconds == pytest.approx(2.0, rel=0.15)


def test_quality_gate_clips_every_observable_term() -> None:
    clipped = _quality_gate(2.0, 2.0, 2.0, 2.0, 2.0)
    boundary = _quality_gate(1.0, 1.0, 1.0, 1.0, 1.0)
    assert clipped == pytest.approx(boundary)
    assert 0.0 < clipped <= 0.75


def test_folds_are_sequence_disjoint_and_seeded() -> None:
    ids = [f"s{i}" for i in range(12)]
    a = assigned_folds(ids, seed=7, folds=5)
    b = assigned_folds(ids, seed=13, folds=5)
    assert set(a) == set(ids)
    assert set(a.values()) == set(range(5))
    assert a != b
    assert max(np.bincount(list(a.values()))) - min(np.bincount(list(a.values()))) <= 1


def test_simultaneous_bootstrap_requires_all_four_upper_bounds_below_zero() -> None:
    groups = np.asarray(["a", "a", "b", "b", "c", "c"])
    bands = np.asarray([0, 1, 0, 1, 0, 1])
    differences = {name: np.full(6, -2.0) for name in ("dc", "rc", "dj", "rj")}
    result = simultaneous_bootstrap(differences, bands, groups, seed=20261129, replicates=500)
    assert result["passed"] is True
    assert all(v["upper_one_sided_98_75"] < 0 for v in result["contrasts"].values())
    differences["rj"] = np.full(6, 1.0)
    failed = simultaneous_bootstrap(differences, bands, groups, seed=20261129, replicates=500)
    assert failed["passed"] is False
