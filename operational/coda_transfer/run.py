"""Predict then score the frozen CODa robot-campus radial-proxy pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from operational.clean_ttc_boost.final_refit import load_boost
from operational.phase_geometry import geometry
from operational.phase_geometry.heads import predict_head

SEQUENCES = (0, 1, 2)
RUNS = {
    0: ((400, 799), (4750, 4999), (5600, 5799)),
    1: ((1750, 2249), (2900, 3399)),
    2: ((2400, 2599), (5040, 5339), (5475, 5659), (6850, 7149)),
}
FRAME_SECONDS = 0.1
FRAME_US = 100_000
CANONICAL_WIDTH = 1280.0
CANONICAL_HEIGHT = 720.0


def sha256(path: Path) -> str:
    """Return a streaming SHA-256."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _protocol(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "FROZEN_BEFORE_LABEL_EXTRACTION":
        raise ValueError("CODa protocol is not frozen")
    if value["population"]["sequences"] != list(SEQUENCES):
        raise ValueError("code/protocol sequence mismatch")
    return value


def _label_path(root: Path, sequence: int, frame: int) -> Path:
    return root / "3d_bbox" / "os1" / str(sequence) / f"3d_bbox_os1_{sequence}_{frame}.json"


@lru_cache(maxsize=32)
def _load_frame(root: Path, sequence: int, frame: int) -> dict[str, dict[str, Any]]:
    value = json.loads(_label_path(root, sequence, frame).read_text(encoding="utf-8"))
    return {str(item["instanceId"]): item for item in value["3dbbox"]}


def _matrix(value: dict[str, Any], key: str) -> np.ndarray:
    field = value[key]
    return np.asarray(field["data"], dtype=np.float64).reshape(field["rows"], field["cols"])


def _calibration(root: Path, sequence: int) -> dict[str, Any]:
    directory = root / "calibrations" / str(sequence)
    extrinsic = yaml.safe_load((directory / "calib_os1_to_cam0.yaml").read_text(encoding="utf-8"))
    intrinsic = yaml.safe_load(
        (directory / "calib_cam0_intrinsics.yaml").read_text(encoding="utf-8")
    )
    transform = _matrix(extrinsic, "extrinsic_matrix")
    camera = _matrix(intrinsic, "camera_matrix")
    rotation = transform[:3, :3]
    axis = {
        "orthonormal_max_abs": float(np.abs(rotation.T @ rotation - np.eye(3)).max()),
        "determinant": float(np.linalg.det(rotation)),
    }
    if axis["orthonormal_max_abs"] > 1e-5 or abs(axis["determinant"] - 1.0) > 1e-5:
        raise ValueError(f"sequence {sequence}: invalid OS1-to-cam0 rotation: {axis}")
    return {
        "transform": transform,
        "camera": camera,
        "width": int(intrinsic["image_width"]),
        "height": int(intrinsic["image_height"]),
        "axis": axis,
        "extrinsic_sha256": sha256(directory / "calib_os1_to_cam0.yaml"),
        "intrinsic_sha256": sha256(directory / "calib_cam0_intrinsics.yaml"),
    }


def _corners(item: dict[str, Any]) -> np.ndarray:
    signs = np.asarray(
        [
            [-1, 1, -1],
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, 1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
        ],
        dtype=np.float64,
    )
    size = np.asarray([item["l"], item["w"], item["h"]], dtype=np.float64) / 2.0
    rotation = Rotation.from_euler(
        "xyz", [item["r"], item["p"], item["y"]], degrees=False
    ).as_matrix()
    center = np.asarray([item["cX"], item["cY"], item["cZ"]], dtype=np.float64)
    return (rotation @ (signs * size).T).T + center


def _project(
    item: dict[str, Any], calibration: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any]] | None:
    corners = _corners(item)
    center = np.asarray([[item["cX"], item["cY"], item["cZ"]]], dtype=np.float64)
    points = np.concatenate((corners, center), axis=0)
    homogeneous = np.concatenate((points, np.ones((len(points), 1))), axis=1)
    camera_points = (calibration["transform"] @ homogeneous.T).T[:, :3]
    if not np.isfinite(camera_points).all() or (camera_points[:, 2] <= 0).any():
        return None
    pixels_h = (calibration["camera"] @ camera_points.T).T
    pixels = pixels_h[:, :2] / pixels_h[:, 2:3]
    corner_pixels, center_pixel = pixels[:8], pixels[8]
    raw = np.asarray(
        [
            corner_pixels[:, 0].min(),
            corner_pixels[:, 1].min(),
            corner_pixels[:, 0].max(),
            corner_pixels[:, 1].max(),
        ],
        dtype=np.float64,
    )
    width, height = calibration["width"], calibration["height"]
    if raw[2] < 0 or raw[3] < 0 or raw[0] > width - 1 or raw[1] > height - 1:
        return None
    clipped = raw.copy()
    clipped[[0, 2]] = np.clip(clipped[[0, 2]], 0, width - 1)
    clipped[[1, 3]] = np.clip(clipped[[1, 3]], 0, height - 1)
    if clipped[2] - clipped[0] < 2.0 or clipped[3] - clipped[1] < 2.0:
        return None
    tolerance = 1e-6
    if not (
        raw[0] - tolerance <= center_pixel[0] <= raw[2] + tolerance
        and raw[1] - tolerance <= center_pixel[1] <= raw[3] + tolerance
    ):
        raise ValueError("projected cuboid center lies outside corner envelope")
    scale = np.asarray(
        [CANONICAL_WIDTH / width, CANONICAL_HEIGHT / height] * 2, dtype=np.float64
    )
    return clipped * scale, {
        "trunc_x": bool(raw[0] < 0 or raw[2] > width - 1),
        "trunc_y": bool(raw[1] < 0 or raw[3] > height - 1),
        "center_depth_camera": float(camera_points[8, 2]),
    }


def _anchors(sequence: int) -> list[int]:
    return [
        frame
        for start, end in RUNS[sequence]
        for frame in range(start + 6, end - 4)
    ]


def _cadence(root: Path, sequence: int) -> dict[str, Any]:
    values = np.loadtxt(root / "timestamps" / f"{sequence}.txt", dtype=np.float64)
    frame_indices = sorted(
        {frame for start, end in RUNS[sequence] for frame in range(start, end + 1)}
    )
    differences = np.diff(values[np.asarray(frame_indices, dtype=np.int64)])
    # Discontinuities between separate annotated runs are not cadence samples.
    adjacent = np.diff(np.asarray(frame_indices)) == 1
    differences = differences[adjacent]
    return {
        "samples": int(len(differences)),
        "median_seconds": float(np.median(differences)),
        "mean_seconds": float(np.mean(differences)),
        "max_abs_deviation_from_nominal_seconds": float(np.max(np.abs(differences - 0.1))),
        "nominal_ticks_used_for_model_and_proxy": True,
        "timestamps_sha256": sha256(root / "timestamps" / f"{sequence}.txt"),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "query_id",
        "sequence_id",
        "frame",
        "instance_id",
        "class_id",
        "candidate_ttc",
        "control_ttc",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def predict(
    *, protocol: Path, root: Path, candidate: Path, control: Path, output: Path
) -> dict[str, Any]:
    """Predict from t-6..t projected cuboids, without constructing future targets."""
    import torch

    spec = _protocol(protocol)
    if sha256(candidate) != spec["models"]["candidate_sha256"]:
        raise ValueError("candidate hash differs from protocol")
    if sha256(control) != spec["models"]["control_sha256"]:
        raise ValueError("control hash differs from protocol")
    boost = load_boost(candidate)
    control_state = torch.load(control, map_location="cpu", weights_only=True)
    output_rows: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}
    calibration_records: dict[str, Any] = {}
    cadence: dict[str, Any] = {}
    for sequence in SEQUENCES:
        calibration = _calibration(root, sequence)
        calibration_records[str(sequence)] = {
            key: calibration[key]
            for key in ("width", "height", "axis", "extrinsic_sha256", "intrinsic_sha256")
        }
        cadence[str(sequence)] = _cadence(root, sequence)
        excluded = Counter()
        designs: list[tuple[int, str, str, np.ndarray, float]] = []
        for anchor in _anchors(sequence):
            current = _load_frame(root, sequence, anchor)
            histories = [
                _load_frame(root, sequence, frame) for frame in range(anchor - 6, anchor + 1)
            ]
            for instance_id, item in current.items():
                sequence_items = [frame.get(instance_id) for frame in histories]
                if any(value is None for value in sequence_items):
                    excluded["missing_instance_in_history"] += 1
                    continue
                typed = [value for value in sequence_items if value is not None]
                if any(value["classId"] != item["classId"] for value in typed):
                    excluded["class_change_in_history"] += 1
                    continue
                projections = [_project(value, calibration) for value in typed]
                if any(value is None for value in projections):
                    excluded["history_cuboid_not_fully_projectable"] += 1
                    continue
                valid = [value for value in projections if value is not None]
                boxes = np.stack([value[0] for value in valid])
                raw = geometry.window_features(
                    np.arange(anchor - 6, anchor + 1, dtype=np.int64) * FRAME_US,
                    boxes,
                    anchor * FRAME_US,
                    window_us=600_000,
                )
                raw["trunc_x_current"] = float(valid[-1][1]["trunc_x"])
                raw["trunc_y_current"] = float(valid[-1][1]["trunc_y"])
                raw_array = np.asarray(
                    [[raw[name] for name in geometry.RAW_FIELDS]], dtype=np.float64
                )
                design = geometry.learned_inputs(raw_array)[0]
                phase_anchor = float(
                    np.clip(
                        raw["phi_area"],
                        -geometry.LEARNED_PHASE_CLIP,
                        geometry.LEARNED_PHASE_CLIP,
                    )
                )
                designs.append((anchor, instance_id, item["classId"], design, phase_anchor))
        if designs:
            x = np.stack([value[3] for value in designs]).astype(np.float32)
            anchors = np.asarray([value[4] for value in designs], dtype=np.float32)
            candidate_ttc = boost.predict_ttc(x)
            control_ttc = predict_head(
                control_state, x, anchors, np.zeros((len(x), 2), dtype=np.float32)
            )["ttc"]
            for design, candidate_value, control_value in zip(
                designs, candidate_ttc, control_ttc, strict=True
            ):
                frame, instance_id, class_id, _, _ = design
                output_rows.append(
                    {
                        "query_id": f"{sequence}:{frame}:{instance_id}",
                        "sequence_id": sequence,
                        "frame": frame,
                        "instance_id": instance_id,
                        "class_id": class_id,
                        "candidate_ttc": repr(float(candidate_value)),
                        "control_ttc": repr(float(control_value)),
                    }
                )
        coverage[str(sequence)] = {
            "candidate_anchors": len(_anchors(sequence)),
            "predicted_instance_queries": len(designs),
            "prediction_exclusions": dict(sorted(excluded.items())),
        }
    predictions_path = output / "PREDICTIONS_SEALED.csv"
    _write_csv(predictions_path, output_rows)
    seal = {
        "schema": "phase_ttc_coda_radial_proxy_prediction_seal_v1",
        "status": "SEALED_BEFORE_FUTURE_REFERENCE",
        "protocol_sha256": sha256(protocol),
        "predictions": predictions_path.name,
        "predictions_sha256": sha256(predictions_path),
        "candidate_sha256": sha256(candidate),
        "control_sha256": sha256(control),
        "queries": len(output_rows),
        "coverage": coverage,
        "calibrations": calibration_records,
        "cadence_diagnostic": cadence,
        "future_reference_constructed": False,
        "nominal_tick_seconds": FRAME_SECONDS,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "SEAL.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    return seal


def _summary(prediction: np.ndarray, truth: np.ndarray, sequences: np.ndarray) -> dict[str, Any]:
    rte = np.abs(prediction - truth) / np.abs(truth)
    per_sequence = {
        str(sequence): (
            float(rte[sequences == sequence].mean())
            if (sequences == sequence).any()
            else None
        )
        for sequence in SEQUENCES
    }
    supported = [value for value in per_sequence.values() if value is not None]
    return {
        "mae_s": float(np.abs(prediction - truth).mean()),
        "mean_rte": float(rte.mean()),
        "median_rte": float(np.median(rte)),
        "sequence_macro_rte": float(np.mean(supported)),
        "per_sequence_rte": per_sequence,
    }


def _delta(candidate: dict[str, Any], control: dict[str, Any]) -> dict[str, Any]:
    values = np.asarray(
        [
            candidate["per_sequence_rte"][str(sequence)]
            - control["per_sequence_rte"][str(sequence)]
            for sequence in SEQUENCES
            if candidate["per_sequence_rte"][str(sequence)] is not None
            and control["per_sequence_rte"][str(sequence)] is not None
        ],
        dtype=np.float64,
    )
    if not len(values):
        raise RuntimeError("no supported sequence remains for macro comparison")
    rng = np.random.default_rng(20261129)
    draws = values[rng.integers(0, len(values), size=(10_000, len(values)))].mean(axis=1)
    return {
        "point": float(values.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "supported_sequences": int(len(values)),
        "clusters": int(len(values)),
        "draws": 10_000,
        "seed": 20261129,
        "warning": "descriptive interval with only three or fewer sequence clusters",
    }


def score(*, protocol: Path, root: Path, output: Path, docs: Path) -> dict[str, Any]:
    """Verify the prediction seal, then construct the fixed future radial proxy."""
    spec = _protocol(protocol)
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
    exclusions = Counter()
    scored: list[tuple[dict[str, str], float]] = []
    for row in predictions:
        sequence, anchor = int(row["sequence_id"]), int(row["frame"])
        future = [
            _load_frame(root, sequence, frame).get(row["instance_id"])
            for frame in range(anchor, anchor + 6)
        ]
        if any(item is None for item in future):
            exclusions["missing_instance_in_future"] += 1
            continue
        valid = [item for item in future if item is not None]
        if any(item["classId"] != row["class_id"] for item in valid):
            exclusions["class_change_in_future"] += 1
            continue
        radial = np.hypot(
            np.asarray([item["cX"] for item in valid], dtype=np.float64),
            np.asarray([item["cY"] for item in valid], dtype=np.float64),
        )
        if not np.isfinite(radial).all() or (radial < 0.5).any() or (radial > 120.0).any():
            exclusions["invalid_or_out_of_range_radial_distance"] += 1
            continue
        slope = float(np.polyfit(np.arange(6) * FRAME_SECONDS, radial, 1)[0])
        if abs(slope) < 0.1:
            exclusions["absolute_radial_speed_below_0_1_mps"] += 1
            continue
        proxy = -float(radial[0]) / slope
        if not 0.1 <= abs(proxy) <= 60.0:
            exclusions["absolute_proxy_ttc_outside_0_1_to_60_s"] += 1
            continue
        scored.append((row, proxy))
    if not scored:
        raise RuntimeError("CODa proxy support is empty; no metric will be emitted")
    truth = np.asarray([value for _, value in scored], dtype=np.float64)
    candidate_values = np.asarray([float(row["candidate_ttc"]) for row, _ in scored])
    control_values = np.asarray([float(row["control_ttc"]) for row, _ in scored])
    sequences = np.asarray([int(row["sequence_id"]) for row, _ in scored], dtype=np.int64)
    supported = [int(sequence) for sequence in SEQUENCES if (sequences == sequence).any()]
    candidate_summary = _summary(candidate_values, truth, sequences)
    control_summary = _summary(control_values, truth, sequences)
    result = {
        "schema": "phase_ttc_coda_radial_proxy_transfer_result_v1",
        "status": "COMPLETE_DESCRIPTIVE_ROBOT_CAMPUS_PROXY",
        "claim_boundary": spec["claim_boundary"],
        "coverage": {
            "predicted_queries": len(predictions),
            "valid_reference_queries": len(scored),
            "sequences_requested": len(SEQUENCES),
            "sequences_with_valid_reference": len(supported),
            "supported_sequence_ids": supported,
            "score_exclusions": dict(sorted(exclusions.items())),
            "valid_reference_per_sequence": {
                str(sequence): int((sequences == sequence).sum()) for sequence in SEQUENCES
            },
        },
        "candidate": candidate_summary,
        "control": control_summary,
        "candidate_minus_control": _delta(candidate_summary, control_summary),
        "protocol_sha256": sha256(protocol),
        "seal_sha256": sha256(seal_path),
        "predictions_sha256": sha256(predictions_path),
        "future_reference_constructed_only_after_seal_verification": True,
        "nominal_tick_seconds": FRAME_SECONDS,
        "reranking_or_adjustment": False,
    }
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--docs", type=Path)
    args = parser.parse_args()
    if args.stage == "predict":
        if args.candidate is None or args.control is None:
            parser.error("predict requires --candidate and --control")
        result = predict(
            protocol=args.protocol,
            root=args.root,
            candidate=args.candidate,
            control=args.control,
            output=args.output,
        )
    else:
        if args.docs is None:
            parser.error("score requires --docs")
        result = score(
            protocol=args.protocol, root=args.root, output=args.output, docs=args.docs
        )
    print(json.dumps({"status": result["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
