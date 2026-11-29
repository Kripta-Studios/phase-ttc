from __future__ import annotations

import numpy as np

from operational.event_proposal_saliency.cache import derive
from operational.event_proposal_saliency.selection import mixed_proposals, saliency_rows


def test_saliency_rows_are_bounded_and_label_free() -> None:
    raster = np.zeros((2, 180, 320), dtype=np.uint8)
    raster[:, 40:60, 80:110] = 100
    rows = saliency_rows(raster)
    assert 1 <= len(rows) <= 8
    assert all(row["source"] == "causal_event_saliency" for row in rows)
    assert all(len(row["box"]) == 4 for row in rows)


def test_mixed_proposals_respect_fixed_budget() -> None:
    carry = [
        {"id": str(index), "box": [index * 35.0, 0.0, index * 35.0 + 20.0, 20.0]}
        for index in range(30)
    ]
    raster = np.zeros((2, 180, 320), dtype=np.uint8)
    raster[:, 100:120, 200:230] = 100
    rows = mixed_proposals(carry, raster)
    assert len(rows) <= 32
    assert sum(row.get("source") != "causal_event_saliency" for row in rows) <= 24


def test_derived_cache_physically_excludes_boxes(tmp_path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    images = np.zeros((2, 2, 180, 320), dtype=np.uint8)
    times = np.asarray([10, 20], dtype=np.int64)
    ends = np.asarray([1, 2], dtype=np.int64)
    np.savez_compressed(
        source / "sequence.npz",
        images=images,
        times=times,
        ends=ends,
        boxes=np.ones((2, 1, 4), dtype=np.float32),
    )
    tokens = tmp_path / "tokens.json"
    tokens.write_text('{"sequence_ids":["sequence"]}', encoding="utf-8")
    output = tmp_path / "derived"
    derive(source, output, tokens)
    with np.load(output / "sequence.npz") as archive:
        assert set(archive.files) == {"images", "times", "ends"}
