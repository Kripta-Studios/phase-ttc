"""Materialize exact raw definitions for a frozen dev32 history panel."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from e_jepa_ttc.rgb_port.data import history_observations
from operational.dev32_outer.dev32_history import HISTORY_COLUMNS


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _canonical(value: dict[str, object]) -> str:
    def plain(item: object) -> object:
        if isinstance(item, np.ndarray):
            return plain(item.tolist())
        if isinstance(item, list):
            return [plain(child) for child in item]
        if isinstance(item, dict):
            return {str(key): plain(child) for key, child in item.items()}
        return item

    query_specific = {"sample_token", "query_time_us", "query_age_us"}
    fixed = {key: child for key, child in value.items() if key not in query_specific}
    return json.dumps(plain(fixed), sort_keys=True, separators=(",", ":"))


def run(args: argparse.Namespace) -> dict[str, Any]:
    with np.load(args.history_panel, allow_pickle=False) as archive:
        tokens = archive["sample_token"].astype(str)
        expected_ids = archive["observation_id"].astype(str)
        expected_valid = archive["valid"].astype(bool)
    pieces = [pd.read_parquet(path, columns=HISTORY_COLUMNS) for path in args.role_rows]
    rows = pd.concat(pieces, ignore_index=True).set_index("sample_token", drop=False)
    if len(tokens) != len(np.unique(tokens)) or not set(tokens) <= set(rows.index):
        raise ValueError("history panel tokens are duplicated or absent from role rows")
    definitions: dict[str, dict[str, object]] = {}
    query_ids = np.full(expected_ids.shape, "", dtype="U64")
    for query_index, token in enumerate(tokens):
        observations = history_observations(rows.loc[token].to_dict())[-expected_ids.shape[1] :]
        offset = expected_ids.shape[1] - len(observations)
        for local, observation in enumerate(observations):
            slot = offset + local
            identifier = str(observation["observation_id"])
            query_ids[query_index, slot] = identifier
            previous = definitions.get(identifier)
            if previous is not None and _canonical(previous) != _canonical(observation):
                raise ValueError("one observation_id maps to multiple definitions")
            definitions[identifier] = observation
    if not np.array_equal(query_ids, expected_ids) or not np.array_equal(
        query_ids != "", expected_valid
    ):
        raise ValueError("materialized observation identities differ from frozen history panel")

    identifiers = np.asarray(sorted(definitions), dtype="U64")
    count, frames = len(identifiers), 3
    kind = np.full(count, "", dtype="U32")
    frame_id = np.full((count, frames), "", dtype="U160")
    shard = np.full((count, frames), "", dtype="U160")
    member = np.full((count, frames), "", dtype="U96")
    boxes = np.full((count, frames, 4), np.nan, dtype=np.float32)
    producer = np.full((count, frames), -1, dtype=np.int64)
    available = np.full((count, frames), -1, dtype=np.int64)
    sensor = np.full((count, frames), -1, dtype=np.int64)
    frame_valid = np.zeros((count, frames), dtype=bool)
    roi = np.full((count, 4), np.nan, dtype=np.float32)
    anchor = np.zeros(count, dtype=np.int64)
    for index, identifier in enumerate(identifiers):
        observation = definitions[str(identifier)]
        n = len(observation["frame_ids"])
        destination = slice(frames - n, frames)
        kind[index] = str(observation["kind"])
        frame_id[index, destination] = observation["frame_ids"]
        shard[index, destination] = observation["producer_shards"]
        member[index, destination] = observation["producer_members"]
        boxes[index, destination] = np.stack(
            [
                np.asarray(box, dtype=np.float32).reshape(4)
                for box in observation["producer_boxes_xyxy"]
            ]
        )
        producer[index, destination] = observation["producer_times_us"]
        available[index, destination] = observation["producer_available_us"]
        sensor[index, destination] = observation["producer_sensor_times_us"]
        frame_valid[index, destination] = True
        roi[index] = observation["roi_xyxy"]
        anchor[index] = observation["anchor_us"]
    if np.any(np.max(np.where(frame_valid, available, -1), axis=1) > anchor):
        raise ValueError("observation availability violates causal ordering")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        query_sample_token=tokens,
        query_observation_id=query_ids,
        query_valid=expected_valid,
        observation_id=identifiers,
        kind=kind,
        frame_id=frame_id,
        producer_shard=shard,
        producer_member=member,
        producer_boxes_xyxy=boxes,
        producer_times_us=producer,
        producer_available_us=available,
        producer_sensor_times_us=sensor,
        frame_valid=frame_valid,
        roi_xyxy=roi,
        anchor_us=anchor,
    )
    result = {
        "schema": "phase_ttc_dev32_observation_definitions_v1",
        "status": "COMPLETE_EXACT_HISTORY_ID_PARITY",
        "queries": len(tokens),
        "unique_observations": count,
        "history_slots": int(expected_valid.sum()),
        "history_id_parity": True,
        "causal_ordering": True,
        "sources_sha256": {
            "history_panel": sha256(args.history_panel),
            **{str(path): sha256(path) for path in args.role_rows},
        },
        "output_sha256": sha256(args.output),
        "targets_read": False,
        "test12_opened": False,
    }
    args.receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-panel", type=Path, required=True)
    parser.add_argument("--role-rows", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    result = run(parser.parse_args())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
