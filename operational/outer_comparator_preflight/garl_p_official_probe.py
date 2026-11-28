"""Validate a bounded raw GARL materialization against its official 3D labels."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from e_jepa_ttc.data.garl_official_preprocessing import official_square_box
from e_jepa_ttc.data.garlttc_eap import load_garlttc_train_index, normalize_boxes_xyxy
from e_jepa_ttc.data.garlttc_lhr_cache import select_temporal_indices


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    return float(value)  # type: ignore[arg-type]


def validate_probe(
    *,
    probe_manifest: Path,
    garlttc_root: Path,
    p_rows: Path,
) -> dict[str, Any]:
    """Recompute all supervision for the bounded shard from official annotations."""

    manifest = json.loads(probe_manifest.read_text(encoding="utf-8"))
    shards = manifest.get("shards", [])
    if manifest.get("status") != "pass" or len(shards) != 1:
        raise ValueError("bounded official probe manifest is incomplete")
    shard_path = probe_manifest.parent / str(shards[0]["path"])
    if _sha256(shard_path) != shards[0]["sha256"]:
        raise ValueError("bounded official probe shard hash differs")
    with np.load(shard_path, allow_pickle=False) as stored:
        required = {
            "rgb_f16",
            "ttc_s",
            "visible_height",
            "delta_t_s",
            "sample_token",
            "sequence_id",
        }
        if not required.issubset(stored.files):
            raise ValueError("bounded official probe fields are incomplete")
        arrays = {name: stored[name].copy() for name in required}
    tokens = arrays["sample_token"].astype(str)
    if len(tokens) not in range(2, 33) or len(set(tokens)) != len(tokens):
        raise ValueError("bounded official probe must contain 2..32 unique rows")
    p_tokens = set(
        pd.read_parquet(p_rows, columns=["sample_token"])["sample_token"].astype(str)
    )
    if not set(tokens).issubset(p_tokens):
        raise ValueError("bounded official probe contains a non-P token")

    sequences = sorted(set(arrays["sequence_id"].astype(str)))
    source = load_garlttc_train_index(garlttc_root, sequences).merged
    source = source[source["sample_token"].astype(str).isin(set(tokens))].copy()
    source.index = source["sample_token"].astype(str)
    expected_ttc = []
    expected_visible = []
    expected_delta = []
    for token in tokens:
        row = source.loc[token]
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
        max_edge = max(
            official_square_box(boxes, index)[3] - official_square_box(boxes, index)[1]
            for index in range(len(boxes))
        )
        corners = _as_list(row["box3d_Fcam"])
        heights = []
        for index in (first, second):
            xyz = np.asarray(_nested_float(corners[index]), dtype=np.float64).reshape(-1, 3)
            heights.append(
                1694.1323524131867
                * float(row["box3d_h"])
                / float(xyz[:, 2].min())
                * (128.0 / max_edge)
            )
        expected_ttc.append(float(_as_list(row["frame_ttc"])[second]))
        expected_visible.append(heights)
        expected_delta.append((timestamps[second] - timestamps[first]) * 1e-6)

    ttc_equal = np.allclose(arrays["ttc_s"], expected_ttc, rtol=1e-6, atol=1e-6)
    visible_equal = np.allclose(
        arrays["visible_height"], expected_visible, rtol=1e-5, atol=1e-5
    )
    delta_equal = np.allclose(arrays["delta_t_s"], expected_delta, rtol=1e-6, atol=1e-6)
    rgb = arrays["rgb_f16"]
    if rgb.shape != (len(tokens), 2, 3, 128, 128) or not np.isfinite(rgb).all():
        raise ValueError("bounded official RGB tensors are invalid")
    if not (ttc_equal and visible_equal and delta_equal):
        raise ValueError("bounded official supervision does not reproduce from annotations")
    visual_buffer = io.BytesIO()
    np.savez_compressed(
        visual_buffer,
        rgb_f16=arrays["rgb_f16"],
        ttc_s=arrays["ttc_s"],
        visible_height=arrays["visible_height"],
        delta_t_s=arrays["delta_t_s"],
        sample_token=arrays["sample_token"],
        sequence_id=arrays["sequence_id"],
    )
    visual_probe_bytes = visual_buffer.tell()
    return {
        "schema": "phase_ttc_garl_p_official_probe_v1",
        "status": "PASS_RAW_OFFICIAL_INPUT_AND_TARGETS",
        "rows": len(tokens),
        "p_token_subset": True,
        "rgb_shape": list(rgb.shape),
        "rgb_finite": True,
        "ttc_recomputed_equal": bool(ttc_equal),
        "visible_height_recomputed_equal": bool(visible_equal),
        "delta_t_recomputed_equal": bool(delta_equal),
        "supervision_origin": {
            "ttc": "GarlTTC annotations/train.parquet frame_ttc at selected endpoint",
            "visible_height": (
                "GarlTTC annotations/train.parquet box3d_h and box3d_Fcam with official fy "
                "and official square scale"
            ),
        },
        "model_input_excludes_supervision": True,
        "training_started": False,
        "gpu_used": False,
        "probe_manifest_sha256": _sha256(probe_manifest),
        "probe_shard_sha256": _sha256(shard_path),
        "probe_shard_bytes_with_event": shard_path.stat().st_size,
        "visual_only_probe_npz_bytes": visual_probe_bytes,
        "visual_only_full_cache_bytes_linear_projection": math.ceil(
            visual_probe_bytes * 53_890 / len(tokens)
        ),
        "projection_is_not_measured_full_cache": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-manifest", type=Path, required=True)
    parser.add_argument("--garlttc-root", type=Path, required=True)
    parser.add_argument("--p-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = validate_probe(
        probe_manifest=args.probe_manifest,
        garlttc_root=args.garlttc_root,
        p_rows=args.p_rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

