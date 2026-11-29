"""Regression checks for role filters at the label-bearing parquet read boundary."""

from pathlib import Path

import pandas as pd
import pytest

from operational.dev32_outer import mixed_fold, pilot


def test_pilot_filters_sequences_before_reading_ttc(monkeypatch: pytest.MonkeyPatch) -> None:
    def read(path: Path, *, columns: list[str], filters: list) -> pd.DataFrame:
        assert filters == [("sequence_id", "in", ["development"])]
        assert "target_ttc" in columns
        return pd.DataFrame({"sample_token": ["query"], "sequence_id": ["development"]})

    monkeypatch.setattr(pd, "read_parquet", read)
    assert pilot._read_role_rows([Path("role")], {"development"}).sample_token.tolist() == ["query"]


def test_mixed_label_loader_projects_only_requested_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    def read(path: Path, *, columns: list[str], filters: list) -> pd.DataFrame:
        assert filters == [("sample_token", "in", ["train-query"])]
        assert set(columns) == {"target_ttc", "sample_token"}
        return pd.DataFrame({"sample_token": ["train-query"], "target_ttc": [3.0]})

    monkeypatch.setattr(pd, "read_parquet", read)
    assert mixed_fold._load_targets([Path("role")], ["train-query"]) == {"train-query": 3.0}
