from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from operational.dev32_teacher import cache


def test_teacher_view_is_role_filtered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "converted"
    root.mkdir()
    teacher = tmp_path / "teacher"
    teacher.mkdir()
    relation = np.zeros((3, *cache.RELATION_SHAPE), dtype=np.float16)
    valid = np.ones_like(relation, dtype=np.bool_)
    np.savez(
        teacher / "shard_00000.npz",
        ordinals=np.arange(3),
        tokens=np.asarray(["p", "h", "v"]),
        relation_targets=relation,
        relation_valid=valid,
        rgb_sha256=np.full((3, 2), "a" * 64),
    )
    common = {
        "sequence_id": "seq",
        "track_id": "track",
        "teacher_shard": "shard_00000.npz",
        "input_shard": "shard_00000.npz",
        "producer_frame_count": 2,
        "roi_x1": 0.0,
        "roi_y1": 0.0,
        "roi_x2": 1.0,
        "roi_y2": 1.0,
        "teacher_rgb_sha256_0": "a" * 64,
        "teacher_rgb_sha256_1": "a" * 64,
        "dev32_root": "fixture",
        "dev32_shard": "fixture.npz",
        "dev32_shard_sha256": "b" * 64,
        "dev32_local_row": 0,
    }
    frames = []
    role_receipts = {}
    for ordinal, role in enumerate(cache.ROLES):
        row = {
            **common,
            "role": role,
            "role_index": 0,
            "sample_token": role.lower(),
            "source_ordinal": ordinal,
            "teacher_local_row": ordinal,
        }
        frame = pd.DataFrame([row])
        frames.append(frame)
        path = root / f"{role}_VIEW.parquet"
        frame.to_parquet(path, index=False)
        role_receipts[role] = {"view_sha256": cache.sha256(path)}
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows.to_parquet(root / "crosswalk.parquet", index=False)
    receipt = {
        "schema": cache.CROSSWALK_SCHEMA,
        "status": "COMPLETE_VERIFIED",
        "fit_id": "R_A5",
        "rows": 3,
        "role_counts": {role: 1 for role in cache.ROLES},
        "roles": role_receipts,
        "source_teacher": str(teacher),
        "crosswalk_sha256": cache.sha256(root / "crosswalk.parquet"),
        "test12_opened": False,
        "reserve_opened": True,
        "saved_rows_are_dev32_only": True,
        "ttc_labels_read": False,
    }
    (root / "RECEIPT.json").write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setattr(cache, "EXPECTED_ROWS", 3)
    monkeypatch.setattr(cache, "EXPECTED_COUNTS", {role: 1 for role in cache.ROLES})
    view = cache.Dev32TeacherView(root / "RECEIPT.json", "P")
    target, mask = view.get("p")
    assert target.shape == cache.RELATION_SHAPE and bool(mask.all())
    with pytest.raises(KeyError, match="outside"):
        view.get("h")


def test_reserved_path_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Test12/reserve"):
        cache._reject_reserved(tmp_path / "Test12" / "manifest.json")
