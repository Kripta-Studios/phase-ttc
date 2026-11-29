"""Freeze a five-fold natural V panel without consulting targets or model outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from e_jepa_ttc.rgb_port.data import history_observations

from .dev32_history import HISTORY_COLUMNS, _sha256


def _digest(values: list[str]) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def _systematic(frame: pd.DataFrame, count: int) -> pd.DataFrame:
    """Select evenly across causal query time; never condition on T or history length."""
    ordered = frame.sort_values(["query_time_us", "sample_token"], kind="stable")
    if len(ordered) < count:
        raise ValueError(f"sequence has {len(ordered)} rows but quota is {count}")
    positions = np.floor((np.arange(count, dtype=np.float64) + 0.5) * len(ordered) / count)
    return ordered.iloc[positions.astype(np.int64)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mixed-panel", type=Path, required=True)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--role-rows", type=Path, action="append", required=True)
    parser.add_argument("--rows-per-v", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    mixed = json.loads(args.mixed_panel.read_text(encoding="utf-8"))
    partition = json.loads(args.partition.read_text(encoding="utf-8"))
    development = set(map(str, partition["development_sequence_ids"]))
    payload: dict[str, object] = {
        "schema": "phase_ttc_dev32_fivefold_natural_v_panel_v1",
        "status": "FROZEN_BEFORE_NATURAL_V_FIT_OR_LABEL_ACCESS",
        "selection": (
            "P/H copied exactly from the sealed mixed-clean panel; V has near-equal "
            "per-sequence quotas and deterministic systematic sampling over query time. "
            "Selection does not inspect producer_frame_count, history length, or targets."
        ),
        "seed": 20261129,
        "rows_per_v": args.rows_per_v,
        "sources": {
            "mixed_panel": str(args.mixed_panel),
            "mixed_panel_sha256": _sha256(args.mixed_panel),
            "partition": str(args.partition),
            "partition_sha256": _sha256(args.partition),
            "role_rows": [str(path) for path in args.role_rows],
            "role_rows_sha256": {str(path): _sha256(path) for path in args.role_rows},
        },
        "folds": {},
    }
    output_folds = payload["folds"]
    assert isinstance(output_folds, dict)
    for fold_id in range(5):
        original = mixed["folds"][str(fold_id)]
        sequences = sorted(map(str, original["V"]["sequences"]))
        if not set(sequences) <= development:
            raise ValueError("fold contains a non-development sequence")
        # Exact predicate pushdown: only the declared V sequences and no target column.
        rows = pd.concat(
            [
                pd.read_parquet(
                    path,
                    columns=HISTORY_COLUMNS,
                    filters=[("sequence_id", "in", sequences)],
                )
                for path in args.role_rows
            ],
            ignore_index=True,
        )
        if set(rows.sequence_id.astype(str)) != set(sequences):
            raise ValueError("predicate-pushed V source does not cover the frozen sequences")
        base, remainder = divmod(args.rows_per_v, len(sequences))
        selected_parts: list[pd.DataFrame] = []
        quotas: dict[str, int] = {}
        for index, sequence in enumerate(sequences):
            quota = base + int(index < remainder)
            quotas[sequence] = quota
            selected_parts.append(
                _systematic(rows.loc[rows.sequence_id.astype(str) == sequence], quota)
            )
        selected = pd.concat(selected_parts, ignore_index=True).sort_values(
            ["sequence_id", "query_time_us", "sample_token"], kind="stable"
        )
        tokens = selected.sample_token.astype(str).tolist()
        lengths = selected.apply(lambda row: len(history_observations(row)), axis=1).astype(int)
        output_folds[str(fold_id)] = {
            "P": original["P"],
            "H": original["H"],
            "V": {
                "tokens": tokens,
                "tokens_sha256": _digest(tokens),
                "sequences": sequences,
                "sequence_quotas": quotas,
                "t2": int((selected.producer_frame_count.astype(int) == 2).sum()),
                "t3": int((selected.producer_frame_count.astype(int) == 3).sum()),
                "history_length_counts": {
                    str(value): int((lengths == value).sum()) for value in sorted(lengths.unique())
                },
            },
        }
    args.output.parent.mkdir(parents=True, exist_ok=False)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "sha256": _sha256(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
