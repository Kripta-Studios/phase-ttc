from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from operational import per_object_events


def test_references_pushes_calendar_filters_into_both_parquet_scans(
    monkeypatch: Any, tmp_path: Path
) -> None:
    calls: list[tuple[str, Any]] = []

    def read_parquet(path: Path, *, columns: list[str], filters: Any) -> pd.DataFrame:
        calls.append((path.as_posix(), filters))
        if "annotations" in path.as_posix():
            assert filters == [("sample_token", "in", ["dev:a"])]
            return pd.DataFrame({"sample_token": ["dev:a"], "ttc": [2.5]})
        assert filters == [
            [("sequence_id", "==", "dev"), ("timestamp_us", "in", [100])]
        ]
        return pd.DataFrame(
            {
                "sample_token": ["dev:a"],
                "timestamp_us": [100],
                "track_id": ["track"],
                "sequence_id": ["dev"],
                "boxes_xyxy": [[[0.0, 0.0, 10.0, 10.0]]],
            }
        )

    monkeypatch.setattr(pd, "read_parquet", read_parquet)
    result = per_object_events.references(tmp_path, {"dev": [(100, 50)]})
    assert result == {
        "dev": {"100": [{"id": "track", "box": [0.0, 0.0, 10.0, 10.0], "ttc": 2.5}]}
    }
    assert len(calls) == 2
