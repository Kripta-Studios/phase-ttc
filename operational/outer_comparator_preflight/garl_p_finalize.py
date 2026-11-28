"""Reconcile disjoint GARL P producers into one verified COMPLETE manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from operational.outer_comparator_preflight.garl_p_visual_cache import (
    _canonical_sha256,
    _sha256,
    load_exact_p_rows,
)

EXPECTED_RELEASE_COMMIT = "256661242b8a7f5e56aa3c1c02348b30f6e89de6"
REQUIRED_ARRAYS = {
    "rgb_f16",
    "ttc_s",
    "visible_height",
    "delta_t_s",
    "sequence_id",
    "sample_token",
}


def finalize_cache(
    *,
    garlttc_root: Path,
    split_path: Path,
    output_dir: Path,
    shard_size: int = 256,
) -> dict[str, Any]:
    """Verify every shard against frozen row order and publish the global manifest."""

    split = json.loads(split_path.read_text(encoding="utf-8"))
    sequences = list(map(str, split["assignments"]["train"]))
    expected_rows = int(split["expected_train_rows"])
    rows = load_exact_p_rows(garlttc_root, sequences, expected_rows=expected_rows)
    observed_token_hash = hashlib.sha256(
        ("\n".join(sorted(rows["sample_token"].astype(str))) + "\n").encode()
    ).hexdigest()
    if observed_token_hash != split["sample_token_set_sha256"]:
        raise ValueError("frozen split token digest differs")

    expected_shards = math.ceil(expected_rows / shard_size)
    receipts: list[dict[str, Any]] = []
    for index in range(expected_shards):
        start = index * shard_size
        stop = min(start + shard_size, expected_rows)
        base = f"shard-{index:05d}"
        path = output_dir / "train" / f"{base}.npz"
        receipt_path = output_dir / "train" / f"{base}.json"
        if not path.is_file() or not receipt_path.is_file():
            raise ValueError(f"missing shard pair: {base}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        expected_tokens = rows.iloc[start:stop]["sample_token"].astype(str).tolist()
        expected_sequences = rows.iloc[start:stop]["sequence_id"].astype(str).tolist()
        expected_path = f"train/{base}.npz"
        if (
            receipt.get("status") != "COMPLETE"
            or int(receipt.get("index", -1)) != index
            or int(receipt.get("start", -1)) != start
            or int(receipt.get("stop", -1)) != stop
            or int(receipt.get("rows", -1)) != stop - start
            or receipt.get("path") != expected_path
            or int(receipt.get("bytes", -1)) != path.stat().st_size
            or receipt.get("tokens_sha256") != _canonical_sha256(expected_tokens)
            or receipt.get("sha256") != _sha256(path)
        ):
            raise ValueError(f"receipt or bytes differ: {base}")
        with np.load(path, allow_pickle=False) as shard:
            if set(shard.files) != REQUIRED_ARRAYS:
                raise ValueError(f"array schema differs: {base}")
            if any(np.asarray(shard[name]).shape[0] != stop - start for name in shard.files):
                raise ValueError(f"array row count differs: {base}")
            if np.asarray(shard["sample_token"]).astype(str).tolist() != expected_tokens:
                raise ValueError(f"token order differs: {base}")
            if np.asarray(shard["sequence_id"]).astype(str).tolist() != expected_sequences:
                raise ValueError(f"sequence order differs: {base}")
        receipts.append(receipt)

    manifest = {
        "artifact_type": "phase_ttc_garl_p_visual_cache_v1",
        "status": "COMPLETE",
        "release_commit": EXPECTED_RELEASE_COMMIT,
        "variant": "visual_only",
        "role": "P",
        "rows": expected_rows,
        "materialized_rows": expected_rows,
        "sequences": len(sequences),
        "sample_token_set_sha256": observed_token_hash,
        "split_sha256": _sha256(split_path),
        "data_sha256": _sha256(garlttc_root / "data/train.parquet"),
        "annotations_sha256": _sha256(garlttc_root / "annotations/train.parquet"),
        "fields": sorted(REQUIRED_ARRAYS),
        "model_input_fields": ["rgb_f16"],
        "supervision_fields": ["ttc_s", "visible_height", "delta_t_s"],
        "h_v_supervision_read": False,
        "shard_size": shard_size,
        "expected_shards": expected_shards,
        "total_bytes": sum(int(item["bytes"]) for item in receipts),
        "shards": receipts,
        "materialization_partitions": [
            {"producer": "windows_local", "first_shard": 0, "last_shard": 47},
            {"producer": "cpu_pod", "first_shard": 48, "last_shard": 178},
            {"producer": "validation_pod", "first_shard": 179, "last_shard": 210},
        ],
        "timing_policy": (
            "materialization timings are producer-local and not a training benchmark"
        ),
        "training_started": False,
        "gpu_used": False,
        "completed_utc": datetime.now(UTC).isoformat(),
        "finalizer_sha256": _sha256(Path(__file__)),
    }
    temporary = output_dir / "manifest.json.tmp"
    temporary.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, output_dir / "manifest.json")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garlttc-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard-size", type=int, default=256)
    args = parser.parse_args()
    result = finalize_cache(
        garlttc_root=args.garlttc_root,
        split_path=args.split,
        output_dir=args.output,
        shard_size=args.shard_size,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
