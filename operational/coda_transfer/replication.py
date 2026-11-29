"""Terminal fixed CODa replication over twelve preregistered traversals."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from operational.clean_ttc_boost.final_refit import load_boost
from operational.phase_geometry import geometry
from operational.phase_geometry.heads import predict_head

from .run import FRAME_SECONDS, FRAME_US, _calibration, _load_frame, _project, sha256

SEQUENCES = (11, 10, 5, 19, 9, 6, 16, 3, 15, 13, 18, 4)
DATES = {
    3: "20230117",
    4: "20230118",
    5: "20230118",
    6: "20230126",
    9: "20230127",
    10: "20230130",
    11: "20230203",
    13: "20230206",
    15: "20230207",
    16: "20230208",
    18: "20230209",
    19: "20230209",
}
PAYLOADS = {
    11: ((2069, 2143), (5169, 5243)),
    10: ((5938, 6012), (11519, 11593)),
    5: ((1821, 1895), (1924, 1998)),
    19: ((2740, 2814), (2815, 2889)),
    9: ((9361, 9435), (2541, 2615)),
    6: ((8455, 8529), (9094, 9168)),
    16: ((11237, 11311), (5816, 5890)),
    3: ((1930, 2004), (12020, 12094)),
    15: ((135, 209), (218, 292)),
    13: ((11209, 11283), (10716, 10790)),
    18: ((2040, 2114), (6533, 6607)),
    4: ((6675, 6749), (6896, 6970)),
}


def _protocol(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "FROZEN_BEFORE_REPLICATION_LABEL_DOWNLOAD":
        raise ValueError("replication protocol is not frozen")
    if value["selection"]["selected_sequences"] != list(SEQUENCES):
        raise ValueError("code/protocol sequence mismatch")
    return value


def _anchors(sequence: int) -> list[int]:
    return [frame for start, _ in PAYLOADS[sequence] for frame in range(start + 6, start + 70)]


def _cadence(root: Path, sequence: int) -> dict[str, Any]:
    timestamps = np.loadtxt(root / "timestamps" / f"{sequence}.txt", dtype=np.float64)
    differences = np.concatenate(
        [np.diff(timestamps[start : end + 1]) for start, end in PAYLOADS[sequence]]
    )
    return {
        "samples": int(len(differences)),
        "median_seconds": float(np.median(differences)),
        "p01_seconds": float(np.quantile(differences, 0.01)),
        "p99_seconds": float(np.quantile(differences, 0.99)),
        "minimum_seconds": float(differences.min()),
        "maximum_seconds": float(differences.max()),
        "intervals_over_0_105_seconds": int((differences > 0.105).sum()),
        "intervals_nonpositive": int((differences <= 0).sum()),
        "timestamps_sha256": sha256(root / "timestamps" / f"{sequence}.txt"),
    }


def _write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "query_id",
        "sequence_id",
        "date",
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
    """Run the fixed seven-tick model and seal before future proxy construction."""
    import torch

    spec = _protocol(protocol)
    if sha256(candidate) != spec["models_and_recipe"]["candidate_sha256"]:
        raise ValueError("candidate hash differs")
    if sha256(control) != spec["models_and_recipe"]["control_sha256"]:
        raise ValueError("control hash differs")
    boost = load_boost(candidate)
    control_state = torch.load(control, map_location="cpu", weights_only=True)
    output_rows: list[dict[str, Any]] = []
    coverage: dict[str, Any] = {}
    calibrations: dict[str, Any] = {}
    cadence: dict[str, Any] = {}
    for sequence in SEQUENCES:
        calibration = _calibration(root, sequence)
        calibrations[str(sequence)] = {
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
                history = [frame.get(instance_id) for frame in histories]
                if any(value is None for value in history):
                    excluded["missing_instance_in_history"] += 1
                    continue
                typed = [value for value in history if value is not None]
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
                        "date": DATES[sequence],
                        "frame": frame,
                        "instance_id": instance_id,
                        "class_id": class_id,
                        "candidate_ttc": repr(float(candidate_value)),
                        "control_ttc": repr(float(control_value)),
                    }
                )
        opportunities = sum(len(_load_frame(root, sequence, frame)) for frame in _anchors(sequence))
        coverage[str(sequence)] = {
            "date": DATES[sequence],
            "anchor_ticks": len(_anchors(sequence)),
            "current_instance_opportunities": opportunities,
            "predicted_instance_queries": len(designs),
            "prediction_support_fraction": len(designs) / opportunities if opportunities else None,
            "prediction_exclusions": dict(sorted(excluded.items())),
        }
    predictions_path = output / "PREDICTIONS_SEALED.csv"
    _write_predictions(predictions_path, output_rows)
    seal = {
        "schema": "phase_ttc_coda_replication_prediction_seal_v1",
        "status": "SEALED_BEFORE_FUTURE_REFERENCE",
        "protocol_sha256": sha256(protocol),
        "predictions": predictions_path.name,
        "predictions_sha256": sha256(predictions_path),
        "candidate_sha256": sha256(candidate),
        "control_sha256": sha256(control),
        "queries": len(output_rows),
        "coverage": coverage,
        "calibrations": calibrations,
        "cadence_diagnostic": cadence,
        "future_reference_constructed": False,
        "nominal_tick_seconds": FRAME_SECONDS,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "SEAL.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    return seal


def _metric_rows(
    prediction: np.ndarray, truth: np.ndarray, sequences: np.ndarray
) -> dict[str, Any]:
    absolute = np.abs(prediction - truth)
    relative = absolute / np.abs(truth)
    by_sequence: dict[str, Any] = {}
    for sequence in SEQUENCES:
        mask = sequences == sequence
        by_sequence[str(sequence)] = (
            {
                "rows": int(mask.sum()),
                "mae_s": float(absolute[mask].mean()),
                "mean_rte": float(relative[mask].mean()),
                "median_rte": float(np.median(relative[mask])),
            }
            if mask.any()
            else {"rows": 0, "mae_s": None, "mean_rte": None, "median_rte": None}
        )
    return {
        "rows": int(len(truth)),
        "mae_s": float(absolute.mean()),
        "mean_rte": float(relative.mean()),
        "median_rte": float(np.median(relative)),
        "by_sequence": by_sequence,
    }


def _day_metrics(arm: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for day in sorted(set(DATES.values())):
        members = [sequence for sequence in SEQUENCES if DATES[sequence] == day]
        supported = [arm["by_sequence"][str(sequence)] for sequence in members]
        supported = [value for value in supported if value["rows"] > 0]
        output[day] = (
            {
                "supported_sequences": len(supported),
                "mae_s": float(np.mean([value["mae_s"] for value in supported])),
                "mean_rte": float(np.mean([value["mean_rte"] for value in supported])),
            }
            if supported
            else {"supported_sequences": 0, "mae_s": None, "mean_rte": None}
        )
    return output


def _paired_bootstrap(
    candidate: dict[str, Any], control: dict[str, Any], field: str
) -> dict[str, Any]:
    days = [
        day
        for day in sorted(candidate)
        if candidate[day][field] is not None and control[day][field] is not None
    ]
    values = np.asarray(
        [candidate[day][field] - control[day][field] for day in days], dtype=np.float64
    )
    if not len(values):
        return {"point": None, "ci95": None, "supported_days": 0}
    rng = np.random.default_rng(20261129)
    draws = values[rng.integers(0, len(values), size=(10_000, len(values)))].mean(axis=1)
    return {
        "point": float(values.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "supported_days": len(days),
        "day_ids": days,
        "draws": 10_000,
        "seed": 20261129,
    }


def _diagnostics(
    truth: np.ndarray, candidate: np.ndarray, control: np.ndarray
) -> dict[str, Any]:
    bins = ((0.1, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 30.0), (30.0, 60.0))

    def subset(mask: np.ndarray) -> dict[str, Any]:
        if not mask.any():
            return {"rows": 0, "candidate_mae_s": None, "control_mae_s": None,
                    "candidate_mean_rte": None, "control_mean_rte": None}
        return {
            "rows": int(mask.sum()),
            "candidate_mae_s": float(np.abs(candidate[mask] - truth[mask]).mean()),
            "control_mae_s": float(np.abs(control[mask] - truth[mask]).mean()),
            "candidate_mean_rte": float(
                (np.abs(candidate[mask] - truth[mask]) / np.abs(truth[mask])).mean()
            ),
            "control_mean_rte": float(
                (np.abs(control[mask] - truth[mask]) / np.abs(truth[mask])).mean()
            ),
        }

    return {
        "by_sign": {
            "approaching_positive": subset(truth > 0),
            "receding_negative": subset(truth < 0),
        },
        "by_absolute_ttc": {
            f"{low:g}_{high:g}": subset((np.abs(truth) >= low) & (np.abs(truth) < high))
            for low, high in bins
        },
        "used_for_selection": False,
    }


def _write_scored(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0]) if rows else []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(
    *, protocol: Path, root: Path, output: Path, target_output: Path, docs: Path
) -> dict[str, Any]:
    """Verify the seal, build fixed future proxies, and evaluate once."""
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
    scored: list[dict[str, Any]] = []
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
        scored.append({**row, "proxy_ttc": repr(proxy), "radial_speed_mps": repr(slope)})
    _write_scored(target_output / "SCORED_ROWS.csv", scored)
    truth = np.asarray([float(row["proxy_ttc"]) for row in scored], dtype=np.float64)
    candidate_values = np.asarray([float(row["candidate_ttc"]) for row in scored])
    control_values = np.asarray([float(row["control_ttc"]) for row in scored])
    sequences = np.asarray([int(row["sequence_id"]) for row in scored], dtype=np.int64)
    candidate_metrics = _metric_rows(candidate_values, truth, sequences)
    control_metrics = _metric_rows(control_values, truth, sequences)
    candidate_days = _day_metrics(candidate_metrics)
    control_days = _day_metrics(control_metrics)
    delta_mae = _paired_bootstrap(candidate_days, control_days, "mae_s")
    delta_rte = _paired_bootstrap(candidate_days, control_days, "mean_rte")
    supported_sequences = [
        sequence
        for sequence in SEQUENCES
        if candidate_metrics["by_sequence"][str(sequence)]["rows"] > 0
    ]
    supported_days = [day for day, value in candidate_days.items() if value["mae_s"] is not None]
    success = bool(
        delta_mae["ci95"] is not None
        and delta_rte["ci95"] is not None
        and delta_mae["ci95"][1] < 0
        and delta_rte["ci95"][1] < 0
    )
    result = {
        "schema": "phase_ttc_coda_terminal_replication_result_v1",
        "status": "COMPLETE_TERMINAL_EXTERNAL_REPLICATION",
        "claim_boundary": spec["claim_boundary"],
        "coverage": {
            "predicted_queries": len(predictions),
            "valid_reference_queries": len(scored),
            "sequences_requested": len(SEQUENCES),
            "sequences_with_valid_reference": len(supported_sequences),
            "supported_sequence_ids": supported_sequences,
            "days_requested": len(set(DATES.values())),
            "days_with_valid_reference": len(supported_days),
            "supported_day_ids": supported_days,
            "score_exclusions": dict(sorted(exclusions.items())),
            "prediction": seal["coverage"],
        },
        "candidate": {**candidate_metrics, "by_day": candidate_days},
        "control": {**control_metrics, "by_day": control_days},
        "candidate_minus_control_day_macro": {"mae_s": delta_mae, "mean_rte": delta_rte},
        "frozen_success_rule_passed": success,
        "diagnostics": _diagnostics(truth, candidate_values, control_values),
        "cadence_diagnostic": seal["cadence_diagnostic"],
        "protocol_sha256": sha256(protocol),
        "seal_sha256": sha256(seal_path),
        "predictions_sha256": sha256(predictions_path),
        "scored_rows_path": (target_output / "SCORED_ROWS.csv").as_posix(),
        "scored_rows_sha256": sha256(target_output / "SCORED_ROWS.csv"),
        "future_reference_constructed_only_after_seal_verification": True,
        "no_tuning_reranking_substitution_or_replacement": True,
        "no_more_experiments": True,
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
    parser.add_argument("--target-output", type=Path)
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
        if args.target_output is None or args.docs is None:
            parser.error("score requires --target-output and --docs")
        result = score(
            protocol=args.protocol,
            root=args.root,
            output=args.output,
            target_output=args.target_output,
            docs=args.docs,
        )
    print(json.dumps({"status": result["status"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
