"""Seal label-free dev32 query census and sampled T2/T3 identities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .dev32_history import _sha256


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--role-rows", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    partition = json.loads(args.partition.read_text(encoding="utf-8"))
    sequences = sorted(map(str, partition["development_sequence_ids"]))
    rows = pd.concat(
        [
            pd.read_parquet(
                path,
                columns=["sample_token", "sequence_id", "producer_frame_count"],
                filters=[("sequence_id", "in", sequences)],
            )
            for path in args.role_rows
        ],
        ignore_index=True,
    )
    if len(rows) != 69_448 or rows.sample_token.astype(str).nunique() != 69_448:
        raise ValueError("development census is not 69,448 unique queries")
    panel = json.loads(args.panel.read_text(encoding="utf-8"))["folds"]
    sampled = [token for fold in panel.values() for token in fold["V"]["tokens"]]
    indexed = rows.set_index("sample_token", verify_integrity=True)
    selected = indexed.loc[sampled]
    payload = {
        "schema": "phase_ttc_dev32_natural_label_free_census_v1",
        "status": "FROZEN_BEFORE_NATURAL_V_LABEL_OR_METRIC_ACCESS",
        "rows": len(rows),
        "sequences": len(sequences),
        "t2_rows": int((rows.producer_frame_count.astype(int) == 2).sum()),
        "t3_rows": int((rows.producer_frame_count.astype(int) == 3).sum()),
        "t2_fraction": float((rows.producer_frame_count.astype(int) == 2).mean()),
        "sequence_counts": {
            str(key): int(value)
            for key, value in rows.sequence_id.astype(
                str
            ).value_counts().sort_index().items()
        },
        "sampled_producer_frame_count": {
            str(token): int(value)
            for token, value in zip(sampled, selected.producer_frame_count.astype(int), strict=True)
        },
        "panel_sha256": _sha256(args.panel),
        "partition_sha256": _sha256(args.partition),
        "role_rows_sha256": {str(path): _sha256(path) for path in args.role_rows},
        "targets_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "rows": len(rows),
                "t2_fraction": payload["t2_fraction"],
                "sha256": _sha256(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
