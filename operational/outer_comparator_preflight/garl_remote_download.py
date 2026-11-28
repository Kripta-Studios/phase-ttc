"""Validate streamed GARL shard batches and publish them without overwrites."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_FIELDS = frozenset(
    {"rgb_f16", "ttc_s", "visible_height", "delta_t_s", "sequence_id", "sample_token"}
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_pair(train: Path, index: int) -> dict[str, Any]:
    stem = f"shard-{index:05d}"
    npz_path = train / f"{stem}.npz"
    sidecar_path = train / f"{stem}.json"
    if not npz_path.is_file() or not sidecar_path.is_file():
        raise FileNotFoundError(f"batch is missing {stem} NPZ or sidecar")
    receipt = json.loads(sidecar_path.read_text(encoding="utf-8"))
    start = index * 256
    if (
        receipt.get("status") != "COMPLETE"
        or int(receipt.get("index", -1)) != index
        or int(receipt.get("start", -1)) != start
        or int(receipt.get("stop", -1)) - start != int(receipt.get("rows", -1))
        or not 0 < int(receipt.get("rows", 0)) <= 256
        or receipt.get("path") != f"train/{stem}.npz"
        or int(receipt.get("bytes", -1)) != npz_path.stat().st_size
        or receipt.get("sha256") != _sha256(npz_path)
    ):
        raise ValueError(f"GARL shard receipt or bytes differ: {stem}")
    with np.load(npz_path, allow_pickle=False) as payload:
        if frozenset(payload.files) != EXPECTED_FIELDS:
            raise ValueError(f"GARL shard fields differ: {stem}")
        rows = int(receipt["rows"])
        if any(len(payload[name]) != rows for name in payload.files):
            raise ValueError(f"GARL shard arrays are not row-aligned: {stem}")
        tokens = payload["sample_token"].astype(str).tolist()
    if receipt.get("tokens_sha256") != _canonical_sha256(tokens):
        raise ValueError(f"GARL shard token hash differs: {stem}")
    return receipt


def publish_verified_batch(
    staging_train: str | Path,
    destination_train: str | Path,
    *,
    start: int,
    stop: int,
) -> dict[str, Any]:
    """Validate a half-open shard range and atomically publish each NPZ then sidecar."""
    if not 0 <= start < stop <= 211:
        raise ValueError("GARL shard range must be nonempty within [0, 211)")
    staging = Path(staging_train).resolve(strict=True)
    destination = Path(destination_train)
    destination.mkdir(parents=True, exist_ok=True)
    admitted: list[tuple[int, dict[str, Any]]] = [
        (index, _validate_pair(staging, index)) for index in range(start, stop)
    ]
    actions: list[str] = []
    for index, receipt in admitted:
        stem = f"shard-{index:05d}"
        source_npz = staging / f"{stem}.npz"
        source_json = staging / f"{stem}.json"
        target_npz = destination / f"{stem}.npz"
        target_json = destination / f"{stem}.json"
        if target_npz.exists() or target_json.exists():
            if not target_npz.is_file() or not target_json.is_file():
                raise FileExistsError(f"refusing to overwrite incomplete existing {stem}")
            existing = _validate_pair(destination, index)
            if existing.get("sha256") != receipt.get("sha256"):
                raise FileExistsError(f"refusing to overwrite nonmatching existing {stem}")
            actions.append("already_present_matching")
            continue
        os.replace(source_npz, target_npz)
        os.replace(source_json, target_json)
        actions.append("published")
    return {
        "schema": "garl_remote_batch_receipt_v1",
        "status": "COMPLETE",
        "indices": list(range(start, stop)),
        "actions": actions,
        "bytes": sum(int(receipt["bytes"]) for _, receipt in admitted),
        "shards": [
            {
                "index": index,
                "bytes": int(receipt["bytes"]),
                "sha256": str(receipt["sha256"]),
                "tokens_sha256": str(receipt["tokens_sha256"]),
            }
            for index, receipt in admitted
        ],
        "remote_copy_deleted": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-train", type=Path, required=True)
    parser.add_argument("--destination-train", type=Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    result = publish_verified_batch(
        args.staging_train,
        args.destination_train,
        start=args.start,
        stop=args.stop,
    )
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "indices": result["indices"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["publish_verified_batch"]
