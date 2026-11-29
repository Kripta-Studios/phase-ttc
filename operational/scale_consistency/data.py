"""Fail-closed dev32 parquet reads for the scale-consistency experiment."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

INPUT_COLUMNS = [
    "sequence_id",
    "sample_token",
    "track_id",
    "timestamp_us",
    "frame_timestamps_us",
    "boxes_xyxy",
]
TARGET_COLUMNS = ["sequence_id", "sample_token", "ttc"]


def load_dev_rows(dataset_root: Path, partition_path: Path, *, targets: bool) -> pd.DataFrame:
    """Read only WP7 development rows, pushing the identity predicate into Parquet."""

    partition = json.loads(partition_path.read_text(encoding="utf-8"))
    development = list(map(str, partition["development_sequence_ids"]))
    sealed = set(map(str, partition["sealed_sequence_ids"]))
    if set(development) & sealed:
        raise ValueError("partition development/sealed identities differ")
    relative = "annotations/train.parquet" if targets else "data/train.parquet"
    columns = TARGET_COLUMNS if targets else INPUT_COLUMNS
    frame = pd.read_parquet(
        dataset_root / relative,
        columns=columns,
        filters=[("sequence_id", "in", development)],
    )
    observed = set(frame["sequence_id"].astype(str))
    if observed - set(development) or observed & sealed:
        raise ValueError("parquet backend returned a sequence outside dev32")
    if len(development) == 32 and observed != set(development):
        raise ValueError("filtered parquet does not cover exactly dev32")
    return frame


__all__ = ["INPUT_COLUMNS", "TARGET_COLUMNS", "load_dev_rows"]

