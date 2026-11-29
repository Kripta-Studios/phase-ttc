"""Inventory, label-safe prediction, and post-seal KITTI radial-TTC proxy scoring."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from operational.clean_ttc_boost.final_refit import load_boost
from operational.phase_geometry import geometry
from operational.phase_geometry.heads import predict_head

SEQUENCES = tuple(f"{index:04d}" for index in range(21))
CANONICAL_WIDTH = 1280.0
CANONICAL_HEIGHT = 720.0
FRAME_US = 100_000


def sha256(path: Path) -> str:
    """Return a streaming SHA-256."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _protocol(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "FROZEN_BEFORE_DATA_VALUES_AND_SCORING":
        raise ValueError("KITTI protocol is not frozen")
    return value


def _dimensions(path: Path) -> dict[str, dict[str, Any]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    records = value.get("sequences", value)
    if set(records) != set(SEQUENCES):
        raise ValueError("DIMENSIONS.json must contain exactly sequences 0000..0020")
    for sequence, record in records.items():
        if int(record["width"]) <= 0 or int(record["height"]) <= 0:
            raise ValueError(f"{sequence}: invalid image dimensions")
        if not record.get("source"):
            raise ValueError(f"{sequence}: dimension source is required")
    return records


def inventory(*, root: Path, dimensions: Path, output: Path) -> dict[str, Any]:
    """Hash required files without parsing label values."""
    dims = _dimensions(dimensions)
    files: dict[str, Any] = {}
    for sequence in SEQUENCES:
        path = root / "training" / "label_02" / f"{sequence}.txt"
        if not path.is_file():
            raise FileNotFoundError(path)
        files[sequence] = {
            "path": path.as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
    payload = {
        "schema": "phase_ttc_kitti_tracking_inventory_v1",
        "status": "COMPLETE_NO_LABEL_VALUES_PARSED",
        "sequences": len(files),
        "files": files,
        "dimensions_sha256": sha256(dimensions),
        "dimensions": dims,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "INVENTORY.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _opaque_2d(path: Path) -> list[dict[str, Any]]:
    """Parse only the 2D prefix; retain no numeric value from the 3D suffix."""
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) < 17:
            raise ValueError(f"{path.name}:{line_number}: expected at least 17 fields")
        # fields[10:] deliberately remain unconverted and are discarded immediately.
        rows.append(
            {
                "frame": int(fields[0]),
                "track_id": int(fields[1]),
                "type": fields[2],
                "truncated": float(fields[3]),
                "occluded": int(fields[4]),
                "alpha": float(fields[5]),
                "bbox": np.asarray([float(value) for value in fields[6:10]], dtype=np.float64),
            }
        )
    return rows


def _canonical_box(box: np.ndarray, width: int, height: int) -> np.ndarray:
    scale = np.asarray(
        [CANONICAL_WIDTH / width, CANONICAL_HEIGHT / height] * 2, dtype=np.float64
    )
    return box * scale


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def predict(
    *, protocol: Path, root: Path, dimensions: Path, candidate: Path, control: Path, output: Path
) -> dict[str, Any]:
    """Predict from seven causal 2D boxes and seal before depth parsing."""
    import torch

    spec = _protocol(protocol)
    dims = _dimensions(dimensions)
    if sha256(candidate) != spec["models"]["candidate_sha256"]:
        raise ValueError("candidate differs from frozen model")
    if sha256(control) != spec["models"]["control_sha256"]:
        raise ValueError("control differs from frozen model")
    model = load_boost(candidate)
    state = torch.load(control, map_location="cpu", weights_only=True)
    predictions: list[dict[str, Any]] = []
    counts: dict[str, Any] = {}
    for sequence in SEQUENCES:
        source = root / "training" / "label_02" / f"{sequence}.txt"
        rows = _opaque_2d(source)
        by_track: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
        excluded = Counter()
        for row in rows:
            if row["type"] == "DontCare" or row["track_id"] < 0:
                excluded["dontcare_or_negative_track"] += 1
                continue
            box = row["bbox"]
            if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                excluded["invalid_2d_box"] += 1
                continue
            by_track[row["track_id"]][row["frame"]] = row
        width = int(dims[sequence]["width"])
        height = int(dims[sequence]["height"])
        sequence_out: list[tuple[dict[str, Any], np.ndarray, float]] = []
        for _track_id, track in by_track.items():
            for frame, current in sorted(track.items()):
                history = [track.get(tick) for tick in range(frame - 6, frame + 1)]
                if any(item is None for item in history):
                    excluded["missing_seven_tick_history"] += 1
                    continue
                typed = [item for item in history if item is not None]
                if any(item["type"] != current["type"] for item in typed):
                    excluded["type_change_in_history"] += 1
                    continue
                boxes_real = np.stack([item["bbox"] for item in typed])
                if (
                    (boxes_real[:, 0] < 0).any()
                    or (boxes_real[:, 1] < 0).any()
                    or (boxes_real[:, 2] >= width).any()
                    or (boxes_real[:, 3] >= height).any()
                ):
                    excluded["box_outside_declared_resolution"] += 1
                    continue
                boxes = np.stack([_canonical_box(box, width, height) for box in boxes_real])
                times = np.arange(frame - 6, frame + 1, dtype=np.int64) * FRAME_US
                raw = geometry.window_features(times, boxes, frame * FRAME_US, window_us=600_000)
                now = boxes_real[-1]
                raw["trunc_x_current"] = float(now[0] <= 1 or now[2] >= width - 1)
                raw["trunc_y_current"] = float(now[1] <= 1 or now[3] >= height - 1)
                raw_array = np.asarray(
                    [[raw[name] for name in geometry.RAW_FIELDS]], dtype=np.float64
                )
                x = geometry.learned_inputs(raw_array)[0]
                anchor = float(
                    np.clip(
                        raw["phi_area"],
                        -geometry.LEARNED_PHASE_CLIP,
                        geometry.LEARNED_PHASE_CLIP,
                    )
                )
                sequence_out.append((current, x, anchor))
        if sequence_out:
            x = np.stack([item[1] for item in sequence_out]).astype(np.float32)
            anchors = np.asarray([item[2] for item in sequence_out], dtype=np.float32)
            candidate_ttc = model.predict_ttc(x)
            control_ttc = predict_head(
                state, x, anchors, np.zeros((len(x), 2), dtype=np.float32)
            )["ttc"]
            for (row, _, _), candidate_value, control_value in zip(
                sequence_out, candidate_ttc, control_ttc, strict=True
            ):
                predictions.append(
                    {
                        "query_id": f"{sequence}:{row['frame']}:{row['track_id']}",
                        "sequence_id": sequence,
                        "frame": row["frame"],
                        "track_id": row["track_id"],
                        "type": row["type"],
                        "candidate_ttc": repr(float(candidate_value)),
                        "control_ttc": repr(float(control_value)),
                    }
                )
        counts[sequence] = {
            "label_rows": len(rows),
            "prediction_eligible": len(sequence_out),
            "prediction_exclusions": dict(sorted(excluded.items())),
        }
    fields = [
        "query_id", "sequence_id", "frame", "track_id", "type", "candidate_ttc", "control_ttc"
    ]
    prediction_path = output / "PREDICTIONS_SEALED.csv"
    _write_csv(prediction_path, fields, predictions)
    seal = {
        "schema": "phase_ttc_kitti_tracking_prediction_seal_v1",
        "status": "SEALED_BEFORE_DEPTH_OPEN",
        "predictions": prediction_path.name,
        "predictions_sha256": sha256(prediction_path),
        "protocol_sha256": sha256(protocol),
        "dimensions_sha256": sha256(dimensions),
        "candidate_sha256": sha256(candidate),
        "control_sha256": sha256(control),
        "queries": len(predictions),
        "per_sequence": counts,
        "numeric_depth_values_opened": False,
        "label_bytes_read": True,
        "numeric_columns_materialized": spec["prediction_stage"]["permitted_numeric_columns"],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "SEAL.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    return seal


def _depth_rows(path: Path) -> dict[tuple[int, int], tuple[str, float]]:
    rows: dict[tuple[int, int], tuple[str, float]] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) < 17:
            raise ValueError(f"{path.name}:{line_number}: expected at least 17 fields")
        frame, track_id = int(fields[0]), int(fields[1])
        if track_id >= 0 and fields[2] != "DontCare":
            rows[(track_id, frame)] = (fields[2], float(fields[15]))
    return rows


def _summary(prediction: np.ndarray, truth: np.ndarray, sequence: np.ndarray) -> dict[str, Any]:
    rte = np.abs(prediction - truth) / np.abs(truth)
    per_sequence = {
        name: (float(rte[sequence == name].mean()) if (sequence == name).any() else None)
        for name in SEQUENCES
    }
    finite_video = [value for value in per_sequence.values() if value is not None]
    return {
        "mae_s": float(np.abs(prediction - truth).mean()),
        "mean_rte": float(rte.mean()),
        "median_rte": float(np.median(rte)),
        "video_macro_rte": float(np.mean(finite_video)),
        "per_sequence_rte": per_sequence,
    }


def _cluster_ci(
    candidate: dict[str, float | None], control: dict[str, float | None], groups: dict[str, str]
) -> dict[str, Any]:
    captures = sorted(set(groups.values()))
    delta_by_capture = []
    for capture in captures:
        members = [sequence for sequence in SEQUENCES if groups[sequence] == capture]
        values = [
            float(candidate[s]) - float(control[s])
            for s in members
            if candidate[s] is not None and control[s] is not None
        ]
        if values:
            delta_by_capture.append(float(np.mean(values)))
    values = np.asarray(delta_by_capture, dtype=np.float64)
    rng = np.random.default_rng(20261129)
    draws = values[rng.integers(0, len(values), size=(10_000, len(values)))].mean(axis=1)
    return {
        "point": float(values.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "clusters": len(values),
        "draws": 10_000,
        "seed": 20261129,
    }


def score(
    *, protocol: Path, root: Path, dimensions: Path, output: Path, docs: Path
) -> dict[str, Any]:
    """Verify the prediction seal, then parse future z and compute fixed proxy metrics."""
    spec = _protocol(protocol)
    dims = _dimensions(dimensions)
    seal_path = output / "SEAL.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    predictions_path = output / seal["predictions"]
    if (
        seal["protocol_sha256"] != sha256(protocol)
        or seal["predictions_sha256"] != sha256(predictions_path)
    ):
        raise ValueError("prediction seal verification failed")
    with predictions_path.open(newline="", encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    depth = {
        sequence: _depth_rows(root / "training" / "label_02" / f"{sequence}.txt")
        for sequence in SEQUENCES
    }
    exclusion = Counter()
    scored: list[dict[str, Any]] = []
    for row in predictions:
        sequence, frame, track_id = row["sequence_id"], int(row["frame"]), int(row["track_id"])
        window = [depth[sequence].get((track_id, tick)) for tick in range(frame, frame + 6)]
        if any(item is None for item in window):
            exclusion["missing_future_window"] += 1
            continue
        typed = [item for item in window if item is not None]
        if any(item[0] != row["type"] for item in typed):
            exclusion["future_type_change"] += 1
            continue
        z = np.asarray([item[1] for item in typed], dtype=np.float64)
        if not np.isfinite(z).all() or (z < 0.1).any() or (z > 200.0).any():
            exclusion["invalid_or_out_of_range_z"] += 1
            continue
        slope = float(np.polyfit(np.arange(6, dtype=np.float64) / 10.0, z, 1)[0])
        if abs(slope) < 0.05:
            exclusion["radial_speed_below_threshold"] += 1
            continue
        proxy = -float(z[0]) / slope
        if not 0.1 <= abs(proxy) <= 60.0:
            exclusion["proxy_ttc_out_of_range"] += 1
            continue
        scored.append({**row, "proxy_ttc": proxy, "radial_speed_mps": slope})
    truth = np.asarray([row["proxy_ttc"] for row in scored], dtype=np.float64)
    candidate = np.asarray([float(row["candidate_ttc"]) for row in scored], dtype=np.float64)
    control = np.asarray([float(row["control_ttc"]) for row in scored], dtype=np.float64)
    sequence = np.asarray([row["sequence_id"] for row in scored])
    candidate_summary = _summary(candidate, truth, sequence)
    control_summary = _summary(control, truth, sequence)
    capture_groups = {
        name: str(dims[name].get("capture_group", name)) for name in SEQUENCES
    }
    result = {
        "schema": "phase_ttc_kitti_tracking_proxy_result_v1",
        "status": "COMPLETE_EXTERNAL_DESCRIPTIVE_PROXY",
        "claim_boundary": spec["claim_boundary"],
        "coverage": {
            "label_rows": int(sum(item["label_rows"] for item in seal["per_sequence"].values())),
            "prediction_eligible": int(seal["queries"]),
            "proxy_target_eligible_and_joint_scored": len(scored),
            "prediction_per_sequence": seal["per_sequence"],
            "score_exclusions": dict(sorted(exclusion.items())),
            "scored_per_sequence": {
                name: int((sequence == name).sum()) for name in SEQUENCES
            },
        },
        "candidate": candidate_summary,
        "control": control_summary,
        "candidate_minus_control_video_macro": _cluster_ci(
            candidate_summary["per_sequence_rte"],
            control_summary["per_sequence_rte"],
            capture_groups,
        ),
        "capture_groups": capture_groups,
        "protocol_sha256": sha256(protocol),
        "seal_sha256": sha256(seal_path),
        "predictions_sha256": sha256(predictions_path),
        "depth_opened_only_after_seal_verification": True,
        "reranking_or_adjustment": False,
    }
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inventory", "predict", "score"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dimensions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--docs", type=Path)
    args = parser.parse_args()
    _protocol(args.protocol)
    if args.stage == "inventory":
        result = inventory(root=args.root, dimensions=args.dimensions, output=args.output)
    elif args.stage == "predict":
        if args.candidate is None or args.control is None:
            parser.error("predict requires --candidate and --control")
        result = predict(
            protocol=args.protocol,
            root=args.root,
            dimensions=args.dimensions,
            candidate=args.candidate,
            control=args.control,
            output=args.output,
        )
    else:
        if args.docs is None:
            parser.error("score requires --docs")
        result = score(
            protocol=args.protocol,
            root=args.root,
            dimensions=args.dimensions,
            output=args.output,
            docs=args.docs,
        )
    print(json.dumps({"status": result["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
