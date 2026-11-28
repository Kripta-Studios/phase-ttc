"""Independent full-population audit of GARL P supervision arrays.

The auditor never imports the materializer and never opens ``rgb_f16.npy``.
It reconstructs the three stored targets directly from the filtered public
parquets and reads only small NPY members from each cache ZIP.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import platform
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

JOIN_KEYS = ("sequence_id", "sample_token", "track_id", "public_track_id", "timestamp_us")
DATA_COLUMNS = JOIN_KEYS + ("boxes_xyxy", "frame_timestamps_us")
SUPERVISION_COLUMNS = JOIN_KEYS + ("frame_ttc", "box3d_h", "box3d_Fcam")
ALLOWED_MEMBERS = (
    "sample_token.npy",
    "sequence_id.npy",
    "ttc_s.npy",
    "visible_height.npy",
    "delta_t_s.npy",
)
FY = 1694.1323524131867
F32_EPS_X4 = float(np.finfo(np.float32).eps * 4.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _as_list(value: object) -> list[Any]:
    if hasattr(value, "as_py"):
        value = value.as_py()  # type: ignore[union-attr]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            value = json.loads(value)
    if not isinstance(value, (list, tuple)):
        return [value]
    return list(value)


def _nested_float(value: object) -> object:
    if hasattr(value, "as_py"):
        value = value.as_py()  # type: ignore[union-attr]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_nested_float(item) for item in value]
    return float(value)  # type: ignore[arg-type]


def _box_list(value: object) -> list[tuple[float, float, float, float]]:
    items = _as_list(value)
    if len(items) == 4 and all(np.isscalar(item) for item in items):
        items = [items]
    boxes = []
    for item in items:
        coords = _as_list(item)
        if len(coords) != 4:
            raise ValueError("bbox must have four coordinates")
        boxes.append(tuple(float(coord) for coord in coords))
    return boxes


def _nearest_index(timestamps: np.ndarray, target_us: int) -> tuple[int, int]:
    distances = np.abs(timestamps.astype(np.int64) - np.int64(target_us))
    index = int(np.argmin(distances))
    return index, int(distances[index])


def _reconstruct(row: pd.Series) -> tuple[np.float32, np.ndarray, np.float32]:
    timestamps = np.asarray(_as_list(row["frame_timestamps_us"]), dtype=np.int64)
    second, second_error = _nearest_index(timestamps, int(row["timestamp_us"]))
    first, first_error = _nearest_index(timestamps, int(row["timestamp_us"]) - 100_000)
    if first >= second or first_error > 25_000 or second_error > 25_000:
        raise ValueError("no valid causal 100 ms endpoint pair")
    ttc_values = _as_list(row["frame_ttc"])
    ttc = np.float32(float(ttc_values[second]))
    delta = np.float32((int(timestamps[second]) - int(timestamps[first])) * 1e-6)
    boxes = _box_list(row["boxes_xyxy"])
    max_edge = max(
        max(int(box[2]) - int(box[0]), int(box[3]) - int(box[1])) for box in boxes
    )
    if max_edge <= 0:
        raise ValueError("nonpositive shared bbox edge")
    corners = _as_list(row["box3d_Fcam"])
    height = float(row["box3d_h"])
    visible = []
    for index in (first, second):
        xyz = np.asarray(_nested_float(corners[index]), dtype=np.float64).reshape(-1, 3)
        depth = float(xyz[:, 2].min())
        if depth <= 0:
            raise ValueError("nonpositive cuboid depth")
        visible.append(FY * height / depth * (128.0 / max_edge))
    return ttc, np.asarray(visible, dtype=np.float32), delta


def _read_allowed(path: Path) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(path, "r") as archive:
        names = set(archive.namelist())
        if "rgb_f16.npy" not in names or not set(ALLOWED_MEMBERS).issubset(names):
            raise ValueError(f"cache member inventory differs: {path}")
        for name in ALLOWED_MEMBERS:
            with archive.open(name, "r") as stream:
                arrays[name.removesuffix(".npy")] = np.lib.format.read_array(
                    io.BytesIO(stream.read()), allow_pickle=False
                )
    return arrays


def _metric(expected: np.ndarray, observed: np.ndarray) -> dict[str, object]:
    if expected.dtype != np.float32 or observed.dtype != np.float32:
        raise ValueError("target arrays must be float32")
    difference = np.abs(expected.astype(np.float64) - observed.astype(np.float64))
    exact = expected.view(np.uint32) == observed.view(np.uint32)
    close = np.isclose(observed, expected, rtol=F32_EPS_X4, atol=F32_EPS_X4)
    return {
        "shape": list(observed.shape),
        "dtype": str(observed.dtype),
        "expected_sha256": hashlib.sha256(expected.tobytes(order="C")).hexdigest(),
        "observed_sha256": hashlib.sha256(observed.tobytes(order="C")).hexdigest(),
        "exact_count": int(exact.sum()),
        "value_count": int(exact.size),
        "allclose_count": int(close.sum()),
        "nonfinite_expected": int((~np.isfinite(expected)).sum()),
        "nonfinite_observed": int((~np.isfinite(observed)).sum()),
        "max_absolute_difference": float(difference.max(initial=0.0)),
        "mean_absolute_difference": float(difference.mean()),
        "bitwise_equal": bool(exact.all()),
        "allclose": bool(close.all()),
    }


def audit(args: argparse.Namespace) -> dict[str, object]:
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_FULL_MEASUREMENT":
        raise ValueError("audit protocol was not frozen before measurement")
    split = json.loads(args.split.read_text(encoding="utf-8"))
    sequences = list(map(str, split["assignments"]["train"]))
    predicate = [("sequence_id", "in", sequences)]
    data = pd.read_parquet(
        args.garlttc_root / "data/train.parquet",
        columns=list(DATA_COLUMNS),
        filters=predicate,
    )
    if set(data["sequence_id"].astype(str)) - set(sequences):
        raise ValueError("data predicate admitted a non-P sequence")
    supervision = pd.read_parquet(
        args.garlttc_root / "annotations/train.parquet",
        columns=list(SUPERVISION_COLUMNS),
        filters=predicate,
    )
    if set(supervision["sequence_id"].astype(str)) - set(sequences):
        raise ValueError("supervision predicate admitted a non-P sequence")
    if data.duplicated(list(JOIN_KEYS)).any() or supervision.duplicated(list(JOIN_KEYS)).any():
        raise ValueError("duplicate official join key")
    rows = data.merge(supervision, on=list(JOIN_KEYS), how="inner", validate="one_to_one")
    rows = rows.sort_values(["sequence_id", "sample_token"], kind="stable").reset_index(drop=True)
    if len(data) != 53_890 or len(supervision) != 53_890 or len(rows) != 53_890:
        raise ValueError("filtered P population differs")
    expected_ttc = np.empty(53_890, dtype=np.float32)
    expected_visible = np.empty((53_890, 2), dtype=np.float32)
    expected_delta = np.empty(53_890, dtype=np.float32)
    for index, row in rows.iterrows():
        ttc, visible, delta = _reconstruct(row)
        expected_ttc[index] = ttc
        expected_visible[index] = visible
        expected_delta[index] = delta
    observed_tokens: list[str] = []
    observed_sequences: list[str] = []
    ttc_parts: list[np.ndarray] = []
    visible_parts: list[np.ndarray] = []
    delta_parts: list[np.ndarray] = []
    shard_indices: list[int] = []
    for shard_index in range(211):
        path = args.cache_train / f"shard-{shard_index:05d}.npz"
        arrays = _read_allowed(path)
        shard_indices.append(shard_index)
        observed_tokens.extend(map(str, arrays["sample_token"].tolist()))
        observed_sequences.extend(map(str, arrays["sequence_id"].tolist()))
        ttc_parts.append(arrays["ttc_s"])
        visible_parts.append(arrays["visible_height"])
        delta_parts.append(arrays["delta_t_s"])
    observed_ttc = np.concatenate(ttc_parts)
    observed_visible = np.concatenate(visible_parts)
    observed_delta = np.concatenate(delta_parts)
    expected_tokens = rows["sample_token"].astype(str).tolist()
    expected_sequences = rows["sequence_id"].astype(str).tolist()
    token_order_equal = observed_tokens == expected_tokens
    sequence_order_equal = observed_sequences == expected_sequences
    metrics = {
        "ttc_s": _metric(expected_ttc, observed_ttc),
        "visible_height": _metric(expected_visible, observed_visible),
        "delta_t_s": _metric(expected_delta, observed_delta),
    }
    passed = (
        token_order_equal
        and sequence_order_equal
        and len(set(observed_tokens)) == 53_890
        and all(metric["bitwise_equal"] for metric in metrics.values())
        and all(metric["nonfinite_expected"] == 0 for metric in metrics.values())
        and all(metric["nonfinite_observed"] == 0 for metric in metrics.values())
    )
    manifest = args.cache_train.parent / "manifest.json"
    result: dict[str, object] = {
        "schema": "phase_ttc_garl_p_target_audit_v1",
        "status": "PASS" if passed else "FAIL",
        "created_utc": datetime.now(UTC).isoformat(),
        "population": {
            "rows": len(rows),
            "shards": len(shard_indices),
            "shard_indices_exact": shard_indices == list(range(211)),
            "unique_tokens": len(set(observed_tokens)),
            "token_order_equal": token_order_equal,
            "sequence_order_equal": sequence_order_equal,
            "expected_token_order_sha256": _canonical_sha256(expected_tokens),
            "observed_token_order_sha256": _canonical_sha256(observed_tokens),
        },
        "metrics": metrics,
        "tolerance": {
            "dtype": "float32",
            "bitwise_primary": True,
            "rtol": F32_EPS_X4,
            "atol": F32_EPS_X4,
        },
        "io_guard": {
            "npz_members_read": list(ALLOWED_MEMBERS),
            "rgb_member_opened": False,
            "rgb_bytes_decompressed": 0,
            "full_npz_hash_computed": False,
            "dataset_mutated": False,
        },
        "independence": {
            "materializer_imported": False,
            "reimplementation": (
                "standalone nearest-endpoint, integer shared-edge, "
                "cuboid-depth projection"
            ),
            "shared_inputs_only": "public filtered parquets, frozen split, stored target arrays",
        },
        "inputs": {
            "split_sha256": _sha256(args.split),
            "protocol_sha256": _sha256(args.protocol),
            "data_sha256": _sha256(args.garlttc_root / "data/train.parquet"),
            "annotations_sha256": _sha256(args.garlttc_root / "annotations/train.parquet"),
            "cache_manifest_sha256": _sha256(manifest) if manifest.is_file() else None,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "host": platform.node(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--garlttc-root", type=Path, required=True)
    parser.add_argument("--cache-train", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
