"""Materialize a global GARL shard interval from pinned public RGB archives.

This is a transport wrapper around the admitted visual-only producer.  It keeps
at most two raw RGB tar files resident, verifies every download against the
pinned eAP inventory, and preserves the global shard indices and token order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import time
import urllib.request
from collections import OrderedDict
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from operational.outer_comparator_preflight import garl_p_visual_cache as producer

EAP_REPOSITORY = "NAIL-HNU/eAP-dataset"
EAP_REVISION = "a814a946e60d37f7242358af5f344542177e50c5"
RELEASE_COMMIT = "256661242b8a7f5e56aa3c1c02348b30f6e89de6"


def _required_tars(row: dict[str, Any]) -> tuple[str, ...]:
    timestamps = list(map(int, producer._as_list(row["frame_timestamps_us"])))
    first, second, _ = producer.select_temporal_indices(
        timestamps,
        anchor_timestamp_us=int(row["timestamp_us"]),
        target_delta_t_s=0.1,
        tolerance_s=0.025,
        context_delta_t_s=0.1,
        context_tolerance_s=0.05,
    )
    paths = producer._as_list(row["rgb_shard_paths"])
    return tuple(sorted({str(paths[first]), str(paths[second])}))


class PinnedTarLRU:
    """Verified public downloads with a strict two-tar resident bound."""

    def __init__(self, root: Path, inventory: dict[str, Any], capacity: int = 2) -> None:
        self.root = root
        self.inventory = inventory
        self.capacity = capacity
        self.resident: OrderedDict[str, None] = OrderedDict()
        self.download_seconds = 0.0
        self.download_bytes = 0

    def _close(self, relative: str) -> None:
        path = self.root / relative
        archives = producer.release_cache._WORKER_TARS
        if archives is not None:
            archive = archives.pop(path, None)
            if archive is not None:
                archive.close()
        path.unlink(missing_ok=True)
        self.resident.pop(relative, None)

    def ensure(self, required: tuple[str, ...]) -> None:
        if len(required) > self.capacity:
            raise ValueError(f"one row requires more than {self.capacity} RGB tar files")
        for relative in list(self.resident):
            if relative not in required and len(self.resident) + sum(
                item not in self.resident for item in required
            ) > self.capacity:
                self._close(relative)
        for relative in required:
            if relative in self.resident:
                self.resident.move_to_end(relative)
                continue
            item = self.inventory["files"].get(relative)
            if not isinstance(item, dict) or not item.get("sha256"):
                raise ValueError(f"missing pinned public inventory entry: {relative}")
            path = self.root / relative
            expected_size = int(item["size_bytes"])
            expected_sha = str(item["sha256"])
            if path.is_file():
                if path.stat().st_size != expected_size or producer._sha256(path) != expected_sha:
                    raise ValueError(f"resident RGB tar differs from pinned inventory: {relative}")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(f".{path.name}.part")
                temporary.unlink(missing_ok=True)
                url = (
                    "https://huggingface.co/datasets/"
                    f"{EAP_REPOSITORY}/resolve/{EAP_REVISION}/{relative}?download=true"
                )
                started = time.perf_counter()
                try:
                    urllib.request.urlretrieve(url, temporary)
                    if temporary.stat().st_size != expected_size:
                        raise ValueError(f"download size differs: {relative}")
                    if producer._sha256(temporary) != expected_sha:
                        raise ValueError(f"download SHA256 differs: {relative}")
                    os.replace(temporary, path)
                finally:
                    temporary.unlink(missing_ok=True)
                self.download_seconds += time.perf_counter() - started
                self.download_bytes += expected_size
            self.resident[relative] = None
            self.resident.move_to_end(relative)
        if len(self.resident) > self.capacity:
            raise AssertionError("raw RGB residence exceeded its sealed bound")

    def close(self) -> None:
        for relative in list(self.resident):
            self._close(relative)


def materialize(args: argparse.Namespace) -> dict[str, Any]:
    split = json.loads(args.split.read_text(encoding="utf-8"))
    sequences = list(map(str, split["assignments"]["train"]))
    expected_rows = int(split["expected_train_rows"])
    rows = producer.load_exact_p_rows(args.garlttc_root, sequences, expected_rows=expected_rows)
    observed_token_hash = hashlib.sha256(
        ("\n".join(sorted(rows["sample_token"].astype(str))) + "\n").encode()
    ).hexdigest()
    if observed_token_hash != split["sample_token_set_sha256"]:
        raise ValueError("official materialization rows differ from frozen P tokens")
    inventory = json.loads(args.inventory.read_text(encoding="utf-8"))
    if inventory.get("repository") != EAP_REPOSITORY or inventory.get("revision") != EAP_REVISION:
        raise ValueError("public eAP inventory identity differs")
    args.output.mkdir(parents=True, exist_ok=True)
    config = producer.GarlReleaseCacheConfig(
        workers=1,
        shard_size=args.shard_size,
        include_rgb=True,
        compression_level=args.compression_level,
        expected_rows=expected_rows,
    )
    producer._init_cached_worker(str(args.eap_root), config, args.normalized_frame_cache)
    cache = PinnedTarLRU(args.eap_root, inventory, capacity=2)
    receipts: list[dict[str, Any]] = []
    started = time.perf_counter()
    started_utc = datetime.now(UTC).isoformat()
    try:
        for shard_index in range(args.start_at_shard, args.stop_before_shard):
            start = shard_index * args.shard_size
            stop = min(start + args.shard_size, len(rows))
            chunk = cast(list[dict[str, Any]], rows.iloc[start:stop].to_dict("records"))
            path = args.output / "train" / f"shard-{shard_index:05d}.npz"
            receipt_path = path.with_suffix(".json")
            expected_tokens = [str(row["sample_token"]) for row in chunk]
            if path.is_file() and receipt_path.is_file():
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if (
                    receipt.get("status") == "COMPLETE"
                    and receipt.get("tokens_sha256")
                    == producer._canonical_sha256(expected_tokens)
                    and receipt.get("sha256") == producer._sha256(path)
                ):
                    receipts.append(receipt)
                    continue
                raise ValueError(f"existing incomplete or changed shard: {path.name}")
            groups: dict[tuple[str, ...], list[tuple[int, dict[str, Any]]]] = {}
            for position, row in enumerate(chunk):
                groups.setdefault(_required_tars(row), []).append((position, row))
            records: list[dict[str, object] | None] = [None] * len(chunk)
            shard_started = time.perf_counter()
            before_download_s = cache.download_seconds
            before_download_b = cache.download_bytes
            while groups:
                required = max(
                    groups,
                    key=lambda pair: (sum(item in cache.resident for item in pair), -len(pair)),
                )
                cache.ensure(required)
                for position, row in groups.pop(required):
                    records[position] = producer._materialize_visual(row)
            complete_records = cast(list[dict[str, object]], records)
            if any(record is None for record in records):
                raise AssertionError("shard materialization left an empty position")
            digest = producer._save_visual_shard(path, complete_records, args.compression_level)
            receipt: dict[str, Any] = {
                "status": "COMPLETE",
                "index": shard_index,
                "start": start,
                "stop": stop,
                "rows": len(complete_records),
                "path": path.relative_to(args.output).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "tokens_sha256": producer._canonical_sha256(expected_tokens),
                "wall_seconds": time.perf_counter() - shard_started,
                "workers": 1,
                "download_seconds": cache.download_seconds - before_download_s,
                "download_bytes": cache.download_bytes - before_download_b,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "eap_revision": EAP_REVISION,
            }
            receipt_path.write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            receipts.append(receipt)
            print(json.dumps(receipt, sort_keys=True), flush=True)
    finally:
        cache.close()
    elapsed = time.perf_counter() - started
    manifest = {
        "artifact_type": "phase_ttc_garl_p_visual_cache_v1",
        "status": "PARTIAL",
        "release_commit": RELEASE_COMMIT,
        "variant": "visual_only",
        "role": "P",
        "rows": len(rows),
        "sequences": len(sequences),
        "sample_token_set_sha256": observed_token_hash,
        "split_sha256": producer._sha256(args.split),
        "data_sha256": producer._sha256(args.garlttc_root / "data/train.parquet"),
        "annotations_sha256": producer._sha256(
            args.garlttc_root / "annotations/train.parquet"
        ),
        "fields": [
            "rgb_f16",
            "ttc_s",
            "visible_height",
            "delta_t_s",
            "sequence_id",
            "sample_token",
        ],
        "model_input_fields": ["rgb_f16"],
        "supervision_fields": ["ttc_s", "visible_height", "delta_t_s"],
        "h_v_supervision_read": False,
        "workers": 1,
        "shard_size": args.shard_size,
        "compression_level": args.compression_level,
        "normalized_frame_cache": args.normalized_frame_cache,
        "started_utc": started_utc,
        "completed_utc": datetime.now(UTC).isoformat(),
        "wall_seconds": elapsed,
        "total_bytes": sum(int(item["bytes"]) for item in receipts),
        "materialized_rows": sum(int(item["rows"]) for item in receipts),
        "expected_shards": 211,
        "start_at_shard": args.start_at_shard,
        "stop_before_shard": args.stop_before_shard,
        "shards": receipts,
        "config": asdict(config),
        "training_started": False,
        "gpu_used": False,
        "source": {
            "repository": EAP_REPOSITORY,
            "revision": EAP_REVISION,
            "inventory_sha256": producer._sha256(args.inventory),
            "max_resident_rgb_tars": 2,
            "download_bytes": cache.download_bytes,
            "download_seconds": cache.download_seconds,
        },
    }
    manifest_path = args.output / "manifest.partial.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eap-root", type=Path, required=True)
    parser.add_argument("--garlttc-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-at-shard", type=int, required=True)
    parser.add_argument("--stop-before-shard", type=int, required=True)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--compression-level", type=int, default=1)
    parser.add_argument("--normalized-frame-cache", type=int, default=4)
    args = parser.parse_args()
    if not 0 <= args.start_at_shard < args.stop_before_shard <= 211:
        parser.error("invalid global shard interval")
    print(json.dumps(materialize(args), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
