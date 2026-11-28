"""Compare two real P RGB rows with the frozen GARL visual preprocessing."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from e_jepa_ttc.data.garl_official_preprocessing import official_resize_roi
from e_jepa_ttc.rgb_port.data import TarFrameReader
from operational.outer_comparator_preflight.garl_p_admission import (
    METADATA_COLUMNS,
    official_visual_square,
    render_report,
)


def _tensor_sha256(value: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(value)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def compare_arrays(official: np.ndarray, prepared: np.ndarray) -> dict[str, Any]:
    """Summarize input equality without serializing pixels."""

    if official.shape != prepared.shape:
        raise ValueError("official and prepared arrays have different shapes")
    difference = np.abs(official.astype(np.float64) - prepared.astype(np.float64))
    return {
        "shape": list(official.shape),
        "allclose": bool(np.allclose(official, prepared, rtol=0.0, atol=1e-6)),
        "mean_absolute_difference": float(difference.mean()),
        "maximum_absolute_difference": float(difference.max()),
        "official_tensor_sha256": _tensor_sha256(official),
        "prepared_tensor_sha256": _tensor_sha256(prepared),
    }


def _normalize_uint8(value: np.ndarray) -> np.ndarray:
    output = value.astype(np.float32) / np.float32(255.0)
    mean = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)[None, :, None, None]
    std = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)[None, :, None, None]
    return (output - mean) / std


def probe_real_rows(
    metadata: pd.DataFrame,
    cache_manifest: dict[str, Any],
    *,
    eap_root: Path,
) -> dict[str, Any]:
    """Read one T2 and one T3 row, never reading TTC or other supervision."""

    indexed = metadata.set_index(metadata["sample_token"].astype(str), drop=False)
    selected = []
    for frame_count in (2, 3):
        shard = next(item for item in cache_manifest["shards"] if int(item["T"]) == frame_count)
        selected.append((frame_count, shard, str(shard["tokens"][0])))
    checks = []
    reader = TarFrameReader(eap_root, max_open=2, max_frame_cache_bytes=0)
    try:
        for frame_count, shard, token in selected:
            row = indexed.loc[token].to_dict()
            with np.load(Path(str(shard["path"])), allow_pickle=False) as archive:
                positions = np.flatnonzero(archive["tokens"].astype(str) == token)
                if len(positions) != 1:
                    raise ValueError("selected prepared shard does not contain token exactly once")
                cached = archive["rgb_uint8"][int(positions[0]), -2:].copy()
            shards = list(map(str, row["producer_shards"][-2:]))
            members = list(map(str, row["producer_members"][-2:]))
            boxes = [list(map(float, box)) for box in row["producer_boxes_xyxy"][-2:]]
            square = official_visual_square(boxes)
            official_frames = []
            for shard_path, member in zip(shards, members, strict=True):
                raw = reader.read_uint8(shard_path, member).transpose(2, 0, 1)
                normalized = _normalize_uint8(raw[None])[0]
                official_frames.append(
                    official_resize_roi(normalized, square, (128, 128)).numpy()
                )
            official = np.stack(official_frames).astype(np.float32)
            prepared = _normalize_uint8(cached)
            comparison = compare_arrays(official, prepared)
            comparison.update(
                {
                    "frame_count_source": frame_count,
                    "sample_token_sha256": hashlib.sha256(token.encode()).hexdigest(),
                    "labels_read": False,
                }
            )
            checks.append(comparison)
    finally:
        reader.close()
    return {
        "status": "FAIL_PREPARED_RGB_INPUT_PARITY",
        "rows": len(checks),
        "t2_rows": 1,
        "t3_rows": 1,
        "allclose": all(bool(item["allclose"]) for item in checks),
        "checks": checks,
        "labels_read": False,
        "raw_media_rows_read": len(checks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p-rows", type=Path, required=True)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--eap-root", type=Path, required=True)
    parser.add_argument("--admission", type=Path, required=True)
    args = parser.parse_args()
    extra = ["producer_shards", "producer_members"]
    metadata = pd.read_parquet(args.p_rows, columns=[*METADATA_COLUMNS, *extra])
    cache_manifest = json.loads(args.cache_manifest.read_text(encoding="utf-8"))
    result = probe_real_rows(metadata, cache_manifest, eap_root=args.eap_root)
    admission = json.loads(args.admission.read_text(encoding="utf-8"))
    admission["real_probe"] = result
    args.admission.write_text(
        json.dumps(admission, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_path = args.admission.with_name("GARL_P_REPORT.md")
    report_path.write_text(render_report(admission), encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

