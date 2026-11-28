"""Materialize exact GARL visual-only P shards without reading H/V supervision."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import shutil
import tarfile
import time
import zipfile
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from PIL import Image

import e_jepa_ttc.data.garl_release_cache as release_cache
from e_jepa_ttc.data.garl_official_preprocessing import (
    official_resize_roi,
    official_square_box,
)
from e_jepa_ttc.data.garl_release_cache import (
    GarlReleaseCacheConfig,
    _init_worker,
    _read_rgb,
)
from e_jepa_ttc.data.garlttc_eap import normalize_boxes_xyxy
from e_jepa_ttc.data.garlttc_lhr_cache import select_temporal_indices

DATA_COLUMNS = (
    "sequence_id",
    "sample_token",
    "track_id",
    "public_track_id",
    "timestamp_us",
    "boxes_xyxy",
    "frame_timestamps_us",
    "rgb_shard_paths",
    "rgb_member_paths",
)
ANNOTATION_COLUMNS = (
    "sequence_id",
    "sample_token",
    "track_id",
    "public_track_id",
    "timestamp_us",
    "frame_ttc",
    "box3d_h",
    "box3d_Fcam",
)
JOIN_KEYS = (
    "sequence_id",
    "sample_token",
    "track_id",
    "public_track_id",
    "timestamp_us",
)


class _NormalizedFrameLRU:
    """Per-worker cache of decoded, normalized full frames before official crop."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("normalized frame cache capacity must be positive")
        self.capacity = capacity
        self.frames: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()

    def read(
        self,
        shard: object,
        member: object,
        square: tuple[int, int, int, int],
        size: int,
    ) -> np.ndarray:
        """Match release ``_read_rgb`` while reusing repeated source frames."""

        if release_cache._WORKER_EAP_ROOT is None or release_cache._WORKER_TARS is None:
            raise RuntimeError("cache worker was not initialized")
        key = (str(shard), str(member))
        normalized = self.frames.get(key)
        if normalized is None:
            path = release_cache._WORKER_EAP_ROOT / key[0]
            archive = release_cache._WORKER_TARS.get(path)
            if archive is None:
                archive = tarfile.open(path, "r")
                release_cache._WORKER_TARS[path] = archive
                while len(release_cache._WORKER_TARS) > 4:
                    _, old = release_cache._WORKER_TARS.popitem(last=False)
                    old.close()
            extracted = archive.extractfile(key[1])
            if extracted is None:
                raise FileNotFoundError(f"{key[1]} inside {path}")
            with extracted, Image.open(extracted) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.uint8).transpose(2, 0, 1)
                normalized = np.array(array, dtype=np.float32, copy=True)
            normalized *= 1.0 / 255.0
            normalized -= np.asarray((0.485, 0.456, 0.406), dtype=np.float32)[:, None, None]
            normalized /= np.asarray((0.229, 0.224, 0.225), dtype=np.float32)[:, None, None]
            self.frames[key] = normalized
            if len(self.frames) > self.capacity:
                self.frames.popitem(last=False)
        else:
            self.frames.move_to_end(key)
        return official_resize_roi(normalized, square, (size, size)).numpy()


def _init_cached_worker(
    eap_root: str,
    config: GarlReleaseCacheConfig,
    normalized_frame_cache: int,
) -> None:
    """Initialize release archive state and install the proven frame LRU."""

    global _read_rgb
    _init_worker(eap_root, config)
    _read_rgb = _NormalizedFrameLRU(normalized_frame_cache).read


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _as_list(value: object) -> list[Any]:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _nested_float(value: object) -> object:
    if isinstance(value, np.ndarray):
        return [_nested_float(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_nested_float(item) for item in value]
    return float(cast(Any, value))


def load_exact_p_rows(
    garlttc_root: Path,
    sequences: list[str],
    *,
    expected_rows: int,
) -> pd.DataFrame:
    """Push the P sequence predicate into both parquet reads before target columns load."""

    filters = [("sequence_id", "in", sequences)]
    data = pd.read_parquet(
        garlttc_root / "data/train.parquet",
        columns=list(DATA_COLUMNS),
        filters=filters,
    )
    annotations = pd.read_parquet(
        garlttc_root / "annotations/train.parquet",
        columns=list(ANNOTATION_COLUMNS),
        filters=filters,
    )
    if set(data["sequence_id"].astype(str)) - set(sequences):
        raise ValueError("data parquet filter admitted a non-P sequence")
    if set(annotations["sequence_id"].astype(str)) - set(sequences):
        raise ValueError("annotation parquet filter admitted a non-P sequence")
    if data.duplicated(list(JOIN_KEYS)).any() or annotations.duplicated(list(JOIN_KEYS)).any():
        raise ValueError("official P source contains duplicate join keys")
    merged = data.merge(
        annotations,
        on=list(JOIN_KEYS),
        how="inner",
        validate="one_to_one",
    )
    if (
        len(data) != expected_rows
        or len(annotations) != expected_rows
        or len(merged) != expected_rows
    ):
        raise ValueError("official P data/annotation population differs")
    return merged.sort_values(["sequence_id", "sample_token"], kind="stable").reset_index(
        drop=True
    )


def _materialize_visual(row: Mapping[str, Any]) -> dict[str, object]:
    timestamps = list(map(int, _as_list(row["frame_timestamps_us"])))
    first, second, _ = select_temporal_indices(
        timestamps,
        anchor_timestamp_us=int(row["timestamp_us"]),
        target_delta_t_s=0.1,
        tolerance_s=0.025,
        context_delta_t_s=0.1,
        context_tolerance_s=0.05,
    )
    boxes = normalize_boxes_xyxy(row["boxes_xyxy"])
    square = official_square_box(boxes, second)
    shards = _as_list(row["rgb_shard_paths"])
    members = _as_list(row["rgb_member_paths"])
    rgb = np.stack(
        [
            _read_rgb(shards[index], members[index], square, 128)
            for index in (first, second)
        ]
    ).astype(np.float16)
    max_edge = max(
        official_square_box(boxes, index)[3] - official_square_box(boxes, index)[1]
        for index in range(len(boxes))
    )
    corners = _as_list(row["box3d_Fcam"])
    visible = []
    for index in (first, second):
        xyz = np.asarray(_nested_float(corners[index]), dtype=np.float64).reshape(-1, 3)
        depth = float(xyz[:, 2].min())
        if depth <= 0:
            raise ValueError("official P cuboid has non-positive camera depth")
        visible.append(1694.1323524131867 * float(row["box3d_h"]) / depth * (128 / max_edge))
    frame_ttc = _as_list(row["frame_ttc"])
    target = float(frame_ttc[second])
    if not math.isfinite(target):
        raise ValueError("official P TTC target is nonfinite")
    return {
        "rgb_f16": rgb,
        "ttc_s": np.float32(target),
        "visible_height": np.asarray(visible, dtype=np.float32),
        "delta_t_s": np.float32((timestamps[second] - timestamps[first]) * 1e-6),
        "sequence_id": str(row["sequence_id"]),
        "sample_token": str(row["sample_token"]),
    }


def _save_visual_shard(path: Path, records: list[dict[str, object]], level: int) -> str:
    arrays = {
        "rgb_f16": np.stack([cast(Any, row["rgb_f16"]) for row in records]),
        "ttc_s": np.asarray([row["ttc_s"] for row in records], dtype=np.float32),
        "visible_height": np.stack([cast(Any, row["visible_height"]) for row in records]),
        "delta_t_s": np.asarray([row["delta_t_s"] for row in records], dtype=np.float32),
        "sequence_id": np.asarray([row["sequence_id"] for row in records]),
        "sample_token": np.asarray([row["sample_token"] for row in records]),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with zipfile.ZipFile(
        temporary,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=level,
        allowZip64=True,
    ) as archive:
        for name, array in arrays.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, array, allow_pickle=False)
            archive.writestr(f"{name}.npy", buffer.getvalue())
    os.replace(temporary, path)
    return _sha256(path)


def _spool_completed_shard(
    path: Path,
    receipt_path: Path,
    receipt: Mapping[str, Any],
    spool_dir: Path,
) -> None:
    """Publish one verified shard to a one-slot cross-disk transfer spool."""

    spool_dir.mkdir(parents=True, exist_ok=True)
    while any(spool_dir.iterdir()):
        time.sleep(2.0)
    temporary = spool_dir / f".{path.name}.part"
    destination = spool_dir / path.name
    shutil.copyfile(path, temporary)
    if _sha256(temporary) != receipt["sha256"]:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"spooled shard hash differs: {path.name}")
    os.replace(temporary, destination)
    (spool_dir / receipt_path.name).write_text(
        json.dumps(dict(receipt), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def build_cache(
    *,
    eap_root: Path,
    garlttc_root: Path,
    split_path: Path,
    output_dir: Path,
    workers: int,
    shard_size: int,
    compression_level: int,
    normalized_frame_cache: int = 4,
    spool_dir: Path | None = None,
    spool_start_index: int = 0,
    start_at_shard: int = 0,
    stop_before_shard: int | None = None,
) -> dict[str, Any]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    sequences = list(map(str, split["assignments"]["train"]))
    expected_rows = int(split["expected_train_rows"])
    rows = load_exact_p_rows(garlttc_root, sequences, expected_rows=expected_rows)
    observed_token_hash = hashlib.sha256(
        ("\n".join(sorted(rows["sample_token"].astype(str))) + "\n").encode()
    ).hexdigest()
    if observed_token_hash != split["sample_token_set_sha256"]:
        raise ValueError("official materialization rows differ from frozen P tokens")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = GarlReleaseCacheConfig(
        workers=workers,
        shard_size=shard_size,
        include_rgb=True,
        compression_level=compression_level,
        expected_rows=expected_rows,
    )
    started = time.perf_counter()
    started_utc = datetime.now(UTC).isoformat()
    shard_receipts: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_cached_worker,
        initargs=(str(eap_root), config, normalized_frame_cache),
    ) as pool:
        for shard_index, start in enumerate(range(0, len(rows), shard_size)):
            if shard_index < start_at_shard:
                continue
            if stop_before_shard is not None and shard_index >= stop_before_shard:
                break
            stop = min(start + shard_size, len(rows))
            path = output_dir / "train" / f"shard-{shard_index:05d}.npz"
            receipt_path = path.with_suffix(".json")
            expected_tokens = rows.iloc[start:stop]["sample_token"].astype(str).tolist()
            if path.is_file() and receipt_path.is_file():
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                if (
                    receipt.get("status") == "COMPLETE"
                    and receipt.get("tokens_sha256") == _canonical_sha256(expected_tokens)
                    and receipt.get("sha256") == _sha256(path)
                ):
                    shard_receipts.append(receipt)
                    if spool_dir is not None and shard_index >= spool_start_index:
                        _spool_completed_shard(path, receipt_path, receipt, spool_dir)
                    continue
                raise ValueError(f"existing incomplete or changed shard: {path.name}")
            chunk = cast(list[dict[str, Any]], rows.iloc[start:stop].to_dict("records"))
            shard_started = time.perf_counter()
            records = list(pool.map(_materialize_visual, chunk, chunksize=4))
            digest = _save_visual_shard(path, records, compression_level)
            receipt = {
                "status": "COMPLETE",
                "index": shard_index,
                "start": start,
                "stop": stop,
                "rows": len(records),
                "path": path.relative_to(output_dir).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest,
                "tokens_sha256": _canonical_sha256(expected_tokens),
                "wall_seconds": time.perf_counter() - shard_started,
                "workers": workers,
            }
            receipt_path.write_text(
                json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            shard_receipts.append(receipt)
            if spool_dir is not None and shard_index >= spool_start_index:
                _spool_completed_shard(path, receipt_path, receipt, spool_dir)
            print(
                json.dumps(
                    {
                        "shard": shard_index,
                        "rows_complete": stop,
                        "total_rows": len(rows),
                        "shard_seconds": receipt["wall_seconds"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
    elapsed = time.perf_counter() - started
    expected_shards = math.ceil(len(rows) / shard_size)
    complete = len(shard_receipts) == expected_shards
    manifest = {
        "artifact_type": "phase_ttc_garl_p_visual_cache_v1",
        "status": "COMPLETE" if complete else "PARTIAL",
        "release_commit": "256661242b8a7f5e56aa3c1c02348b30f6e89de6",
        "variant": "visual_only",
        "role": "P",
        "rows": len(rows),
        "sequences": len(sequences),
        "sample_token_set_sha256": observed_token_hash,
        "split_sha256": _sha256(split_path),
        "data_sha256": _sha256(garlttc_root / "data/train.parquet"),
        "annotations_sha256": _sha256(garlttc_root / "annotations/train.parquet"),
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
        "workers": workers,
        "shard_size": shard_size,
        "compression_level": compression_level,
        "normalized_frame_cache": normalized_frame_cache,
        "started_utc": started_utc,
        "completed_utc": datetime.now(UTC).isoformat(),
        "wall_seconds": elapsed,
        "rows_per_second": len(rows) / elapsed,
        "total_bytes": sum(int(item["bytes"]) for item in shard_receipts),
        "materialized_rows": sum(int(item["rows"]) for item in shard_receipts),
        "expected_shards": expected_shards,
        "start_at_shard": start_at_shard,
        "stop_before_shard": stop_before_shard,
        "shards": shard_receipts,
        "config": asdict(config),
        "training_started": False,
        "gpu_used": False,
        "concurrency_note": (
            "CPU/E materialization; GPU unused; competing E reads are recorded externally"
        ),
        "transfer_spool": None
        if spool_dir is None
        else {"enabled": True, "one_slot": True, "start_index": spool_start_index},
    }
    manifest_path = output_dir / ("manifest.json" if complete else "manifest.partial.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if spool_dir is not None and complete:
        while any(spool_dir.iterdir()):
            time.sleep(2.0)
        temporary_manifest = spool_dir / ".manifest.json.part"
        shutil.copyfile(manifest_path, temporary_manifest)
        os.replace(temporary_manifest, spool_dir / "manifest.json")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eap-root", type=Path, required=True)
    parser.add_argument("--garlttc-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--allow-remote-workers",
        action="store_true",
        help="permit more than the two-worker local CPU budget on an isolated remote host",
    )
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--compression-level", type=int, default=1)
    parser.add_argument("--normalized-frame-cache", type=int, default=4)
    parser.add_argument("--low-priority", action="store_true")
    parser.add_argument("--spool-dir", type=Path)
    parser.add_argument("--spool-start-index", type=int, default=0)
    parser.add_argument("--start-at-shard", type=int, default=0)
    parser.add_argument("--stop-before-shard", type=int)
    args = parser.parse_args()
    if args.workers <= 0 or (args.workers > 2 and not args.allow_remote_workers):
        raise ValueError(
            "local CPU budget permits one or two workers; remote hosts must pass "
            "--allow-remote-workers"
        )
    if args.low_priority:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    result = build_cache(
        eap_root=args.eap_root,
        garlttc_root=args.garlttc_root,
        split_path=args.split,
        output_dir=args.output,
        workers=args.workers,
        shard_size=args.shard_size,
        compression_level=args.compression_level,
        normalized_frame_cache=args.normalized_frame_cache,
        spool_dir=args.spool_dir,
        spool_start_index=args.spool_start_index,
        start_at_shard=args.start_at_shard,
        stop_before_shard=args.stop_before_shard,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

