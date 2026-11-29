"""Inventory dev32 raw-role coverage without opening labels, media or test data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--query-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    frame = pd.read_parquet(
        args.query_index,
        columns=["sample_token", "sequence_id", "producer_frame_count", "rgb_available"],
    )
    folds = {
        fold: set(map(str, protocol["outer_design"][f"fold_{fold}"]))
        for fold in range(5)
    }
    partition = json.loads(args.partition.read_text(encoding="utf-8"))
    dev32 = set(map(str, partition["development_sequence_ids"]))
    sealed = set(map(str, partition["sealed_sequence_ids"]))
    if len(dev32) != 32 or len(sealed) != 8 or dev32 & sealed:
        raise ValueError("expected exact disjoint dev32/sealed8 partition")
    if dev32 | sealed != set().union(*folds.values()):
        raise ValueError("partition does not cover TRAIN40 identities")
    selected = frame.loc[frame["sequence_id"].astype(str).isin(dev32)]
    result = {
        "schema": "phase_ttc_dev32_outer_inventory_v1",
        "status": "RAW_RGB_READY_DINO_REGENERATION_REQUIRED",
        "rows": len(selected), "sequences": selected["sequence_id"].nunique(),
        "unique_tokens": selected["sample_token"].nunique(),
        "rgb_available_rows": int(selected["rgb_available"].sum()),
        "t2_rows": int((selected["producer_frame_count"] == 2).sum()),
        "t3_rows": int((selected["producer_frame_count"] == 3).sum()),
        "test_rows_opened": 0,
        "learned_cache_opened": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
