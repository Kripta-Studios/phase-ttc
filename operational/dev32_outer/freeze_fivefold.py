"""Freeze five mixed T2/T3 dev32 panels before model outputs are opened."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .dev32_history import HISTORY_COLUMNS, _select
from .pilot import _folds


def _digest(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--role-rows", type=Path, action="append", required=True)
    parser.add_argument("--rows-per-role", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    partition = json.loads(args.partition.read_text(encoding="utf-8"))
    blocks = _folds(protocol)
    dev = set(map(str, partition["development_sequence_ids"]))
    rows = pd.concat(
        [pd.read_parquet(path, columns=HISTORY_COLUMNS) for path in args.role_rows],
        ignore_index=True,
    )
    rows = rows.loc[rows.sequence_id.astype(str).isin(dev)].copy()
    payload: dict[str, object] = {
        "schema": "phase_ttc_dev32_fivefold_mixed_panel_v1",
        "status": "FROZEN_BEFORE_MIXED_PANEL_MODEL_OUTPUTS",
        "rows_per_role": args.rows_per_role,
        "selection": "128 T2 plus 128 T3 per role, sequence-balanced, deterministic token order",
        "folds": {},
    }
    folds = payload["folds"]
    assert isinstance(folds, dict)
    for outer in range(5):
        v_seq = blocks[outer] & dev
        h_seq = blocks[(outer + 1) % 5] & dev
        p_seq = dev - v_seq - h_seq
        assigned = {"P": p_seq, "H": h_seq, "V": v_seq}
        fold: dict[str, object] = {}
        for role, sequences in assigned.items():
            selected = _select(
                rows.loc[rows.sequence_id.astype(str).isin(sequences)], args.rows_per_role
            )
            tokens = selected.sample_token.astype(str).tolist()
            fold[role] = {
                "tokens": tokens,
                "tokens_sha256": _digest(tokens),
                "sequences": sorted(sequences),
                "t2": int((selected.producer_frame_count.astype(int) == 2).sum()),
                "t3": int((selected.producer_frame_count.astype(int) == 3).sum()),
            }
        folds[str(outer)] = fold
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
