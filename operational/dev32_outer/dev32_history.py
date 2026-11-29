"""Build exact frozen RGB history identities/timing for a bounded dev32 panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from e_jepa_ttc.rgb_port.data import history_observations
from operational.rgb_port.infer_experts import clock_features

HISTORY_COLUMNS = [
    "sample_token",
    "sequence_id",
    "track_id",
    "role",
    "query_time_us",
    "producer_frame_count",
    "producer_frame_ids",
    "producer_times_us",
    "producer_available_us",
    "producer_sensor_times_us",
    "producer_shards",
    "producer_members",
    "producer_boxes_xyxy",
    "observation_ids",
    "observation_frame_ids",
    "observation_times_us",
    "observation_available_us",
    "observation_sensor_times_us",
    "observation_shards",
    "observation_members",
    "observation_boxes_xyxy",
    "observation_rois_xyxy",
    "observation_anchor_us",
    "observation_query_age_us",
    "rgb_anchor_us",
    "query_delay_us",
    "roi_xyxy",
]


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _select(frame: pd.DataFrame, count: int) -> pd.DataFrame:
    lengths = frame.apply(lambda row: len(history_observations(row)), axis=1)
    frame = frame.copy()
    frame["history_length"] = lengths.astype(int)
    parts: list[pd.DataFrame] = []
    for frame_count, target in ((2, count // 2), (3, count - count // 2)):
        candidates = frame.loc[frame.producer_frame_count.astype(int) == frame_count]
        if frame_count == 3:
            candidates = candidates.loc[candidates.history_length > 1]
        candidates = candidates.sort_values(
            ["sequence_id", "history_length", "sample_token"],
            ascending=[True, False, True],
            kind="stable",
        )
        per_sequence = max(1, target // max(1, candidates.sequence_id.nunique()))
        selected = candidates.groupby("sequence_id", sort=True).head(per_sequence)
        if len(selected) < target:
            selected = pd.concat(
                [
                    selected,
                    candidates.loc[~candidates.index.isin(selected.index)].head(
                        target - len(selected)
                    ),
                ]
            )
        parts.append(selected.head(target))
    chosen = pd.concat(parts)
    chosen = chosen.head(count).sort_values(["sequence_id", "sample_token"], kind="stable")
    if len(chosen) != count:
        raise ValueError("role lacks enough stratified T2/T3 history queries")
    return chosen.reset_index(drop=True)


def _independent_timing(anchors: list[int], arrivals: list[int], query: int) -> np.ndarray:
    result = np.zeros((len(anchors), 4), np.float32)
    previous: int | None = None
    for index, (anchor, arrival) in enumerate(zip(anchors, arrivals, strict=True)):
        result[index] = (
            np.asarray(
                [
                    query - anchor,
                    query - arrival,
                    0 if previous is None else anchor - previous,
                    arrival - anchor,
                ],
                np.float64,
            )
            / 1_000_000
        )
        previous = anchor
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    partition = json.loads(args.partition.read_text(encoding="utf-8"))
    development = set(map(str, partition["development_sequence_ids"]))
    pieces = [pd.read_parquet(path, columns=HISTORY_COLUMNS) for path in args.role_rows]
    all_rows = pd.concat(pieces, ignore_index=True)
    all_rows = all_rows.loc[all_rows.sequence_id.astype(str).isin(development)].copy()
    panels: list[pd.DataFrame] = []
    for role in ("P", "H", "V"):
        panels.append(_select(all_rows.loc[all_rows.role.astype(str) == role], args.rows_per_role))
    panel = pd.concat(panels, ignore_index=True)
    ids = np.full((len(panel), 8), "", dtype="U64")
    timing = np.zeros((len(panel), 8, 4), np.float32)
    valid = np.zeros((len(panel), 8), np.bool_)
    parity_max = 0.0
    lengths: list[int] = []
    for row_index, row in enumerate(panel.to_dict("records")):
        observations = history_observations(row)[-8:]
        anchors = [int(item["anchor_us"]) for item in observations]
        arrivals = [int(max(item["producer_available_us"])) for item in observations]
        query = int(row["query_time_us"])
        historical = clock_features(anchors, arrivals, query)
        independent = _independent_timing(anchors, arrivals, query)
        parity_max = max(parity_max, float(np.max(np.abs(historical - independent))))
        length = len(observations)
        lengths.append(length)
        ids[row_index, -length:] = [str(item["observation_id"]) for item in observations]
        timing[row_index, -length:] = historical
        valid[row_index, -length:] = True
    t3_lengths = [
        length
        for length, count in zip(lengths, panel.producer_frame_count, strict=True)
        if int(count) == 3
    ]
    if parity_max != 0.0 or min(t3_lengths) <= 1 or max(lengths) > 8:
        raise RuntimeError("history timing parity or T3 L2..L8 contract failed")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    output = args.output_dir / "HISTORY_PANEL.npz"
    np.savez_compressed(
        output,
        observation_id=ids,
        timing=timing,
        valid=valid,
        sample_token=panel.sample_token.to_numpy(str),
        sequence_id=panel.sequence_id.to_numpy(str),
        track_id=panel.track_id.to_numpy(str),
        role=panel.role.to_numpy(str),
        producer_frame_count=panel.producer_frame_count.to_numpy(np.int8),
    )
    result = {
        "schema": "phase_ttc_dev32_rgb_history_panel_v1",
        "status": "COMPLETE_T3_MULTI_SLOT_HISTORY_PARITY_PASS",
        "rows": len(panel),
        "rows_per_role": args.rows_per_role,
        "roles": {role: int((panel.role.astype(str) == role).sum()) for role in ("P", "H", "V")},
        "sequences": int(panel.sequence_id.nunique()),
        "t3_rows": int((panel.producer_frame_count.astype(int) == 3).sum()),
        "history_length_min": min(lengths),
        "history_length_max": max(lengths),
        "history_length_counts": {
            str(length): int(lengths.count(length)) for length in sorted(set(lengths))
        },
        "historical_clock_function": "operational.rgb_port.infer_experts.clock_features",
        "timing_parity_max_abs": parity_max,
        "sealed_or_test_rows": 0,
        "targets_read": False,
        "output_sha256": _sha256(output),
        "partition_sha256": _sha256(args.partition),
        "role_rows_sha256": {str(path): _sha256(path) for path in args.role_rows},
        "seconds": time.perf_counter() - started,
    }
    (args.output_dir / "RECEIPT.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--partition", type=Path, required=True)
    value.add_argument("--role-rows", type=Path, action="append", required=True)
    value.add_argument("--rows-per-role", type=int, default=256)
    value.add_argument("--output-dir", type=Path, required=True)
    return value


def main() -> int:
    run(parser().parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
