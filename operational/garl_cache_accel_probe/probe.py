"""Benchmark a tiny normalized-frame LRU without touching the active GARL cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import e_jepa_ttc.data.garl_release_cache as release
from e_jepa_ttc.data.garl_official_preprocessing import official_resize_roi
from operational.outer_comparator_preflight import garl_p_visual_cache as visual


class NormalizedFrameLRU:
    """Small per-worker LRU of full normalized RGB frames."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.frames: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def read(
        self,
        shard: object,
        member: object,
        square: tuple[int, int, int, int],
        size: int,
    ) -> np.ndarray:
        """Mirror ``_read_rgb`` while caching only its pre-crop normalized frame."""
        if release._WORKER_EAP_ROOT is None or release._WORKER_TARS is None:
            raise RuntimeError("cache worker was not initialized")
        key = (str(shard), str(member))
        normalized = self.frames.get(key)
        if normalized is None:
            self.misses += 1
            path = release._WORKER_EAP_ROOT / key[0]
            archive = release._WORKER_TARS.get(path)
            if archive is None:
                import tarfile

                archive = tarfile.open(path, "r")
                release._WORKER_TARS[path] = archive
                while len(release._WORKER_TARS) > 4:
                    _, old = release._WORKER_TARS.popitem(last=False)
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
            self.hits += 1
            self.frames.move_to_end(key)
        return official_resize_roi(normalized, square, (size, size)).numpy()


def digest_records(records: list[dict[str, object]]) -> str:
    """Canonical tensor/content hash for parity checks."""
    digest = hashlib.sha256()
    for record in records:
        for key in ("rgb_f16", "ttc_s", "visible_height", "delta_t_s"):
            value = np.asarray(record[key])
            digest.update(key.encode())
            digest.update(value.dtype.str.encode())
            digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
            digest.update(value.tobytes(order="C"))
        digest.update(str(record["sequence_id"]).encode())
        digest.update(str(record["sample_token"]).encode())
    return digest.hexdigest()


def records_equal(left: list[dict[str, object]], right: list[dict[str, object]]) -> bool:
    if len(left) != len(right):
        return False
    for a, b in zip(left, right, strict=True):
        if a["sequence_id"] != b["sequence_id"] or a["sample_token"] != b["sample_token"]:
            return False
        for key in ("rgb_f16", "ttc_s", "visible_height", "delta_t_s"):
            if not np.array_equal(np.asarray(a[key]), np.asarray(b[key])):
                return False
    return True


def run(args: argparse.Namespace) -> dict[str, Any]:
    split = json.loads(args.split.read_text(encoding="utf-8"))
    rows = visual.load_exact_p_rows(
        args.garlttc_root,
        list(map(str, split["assignments"]["train"])),
        expected_rows=int(split["expected_train_rows"]),
    ).iloc[: args.rows]
    payload = rows.to_dict("records")
    config = release.GarlReleaseCacheConfig(
        workers=1,
        shard_size=args.rows,
        include_rgb=True,
        compression_level=1,
        expected_rows=int(split["expected_train_rows"]),
    )
    original = visual._read_rgb
    lru = NormalizedFrameLRU(args.capacity)

    def baseline_pass() -> tuple[list[dict[str, object]], float]:
        release._init_worker(str(args.eap_root), config)
        visual._read_rgb = original
        started = time.perf_counter()
        records = [visual._materialize_visual(row) for row in payload]
        return records, time.perf_counter() - started

    def candidate_pass() -> tuple[list[dict[str, object]], float]:
        release._init_worker(str(args.eap_root), config)
        visual._read_rgb = lru.read
        started = time.perf_counter()
        records = [visual._materialize_visual(row) for row in payload]
        return records, time.perf_counter() - started

    try:
        if args.candidate_first:
            candidate, candidate_s = candidate_pass()
            baseline, baseline_s = baseline_pass()
        else:
            baseline, baseline_s = baseline_pass()
            candidate, candidate_s = candidate_pass()
    finally:
        visual._read_rgb = original
    parity = records_equal(baseline, candidate)
    baseline_hash = digest_records(baseline)
    candidate_hash = digest_records(candidate)
    if not parity or baseline_hash != candidate_hash:
        raise ValueError("normalized-frame LRU changed materialized tensors")
    return {
        "schema": "garl_p_normalized_frame_lru_probe_v1",
        "rows": len(payload),
        "capacity": args.capacity,
        "candidate_first": bool(args.candidate_first),
        "baseline_seconds": baseline_s,
        "candidate_seconds": candidate_s,
        "speedup": baseline_s / candidate_s,
        "hits": lru.hits,
        "misses": lru.misses,
        "hit_rate": lru.hits / (lru.hits + lru.misses),
        "tensor_sha256": baseline_hash,
        "bit_exact": parity,
        "active_cache_touched": False,
        "gpu_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eap-root", type=Path, required=True)
    parser.add_argument("--garlttc-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--candidate-first", action="store_true")
    args = parser.parse_args()
    if args.rows <= 0:
        raise ValueError("rows must be positive")
    try:
        import psutil

        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except (ImportError, AttributeError):
        pass
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
