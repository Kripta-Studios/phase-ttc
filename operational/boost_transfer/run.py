"""Predict, seal, then score the preregistered clean-box FCWD transfer."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from operational.clean_ttc_boost.final_refit import load_boost
from operational.phase_geometry.geometry import G_FIELDS
from operational.phase_geometry.heads import predict_head
from operational.second_benchmark import fcwd


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def predict(*, protocol: Path, candidate: Path, control: Path, output: Path) -> dict[str, Any]:
    """Generate label-free FCWD predictions and seal their bytes."""
    import torch

    spec = json.loads(protocol.read_text(encoding="utf-8"))
    if spec.get("status") != "FROZEN_BEFORE_FCWD_SCORING":
        raise ValueError("transfer protocol is not frozen")
    if sha256(candidate) != spec["models"]["candidate_sha256"]:
        raise ValueError("candidate hash differs from preregistration")
    if sha256(control) != spec["models"]["control_sha256"]:
        raise ValueError("control hash differs from preregistration")
    if list(G_FIELDS) != spec["compatibility_gate"]["feature_order"]:
        raise ValueError("FCWD/deployment feature order is incompatible")
    root = fcwd.fcwd_root()
    model = load_boost(candidate)
    state = torch.load(control, map_location="cpu", weights_only=True)
    rows: list[dict[str, Any]] = []
    for number in fcwd.SEQUENCES:
        sid = f"FCWD{number}"
        table = fcwd.load_boxes(
            root / "sealed_labels" / f"sequence_{number}" / "bounding_box.csv", sid
        )
        start, end = fcwd.event_span_us(
            root / "inputs" / f"sequence_{number}" / fcwd.HDF5_NAMES[number]
        )
        anchors = fcwd.cohort_anchors(table, start, end)
        query = fcwd.query_geometry(table, anchors, 0, 10)
        x, anchor = fcwd.learned_design(query.raw)
        if x.shape[1] != len(G_FIELDS):
            raise ValueError(f"{sid}: incompatible learned geometry width")
        candidate_ttc = model.predict_ttc(x)
        control_ttc = predict_head(
            state, x, anchor, np.zeros((len(x), 2), dtype=np.float32)
        )["ttc"]
        if not np.isfinite(candidate_ttc).all() or not np.isfinite(control_ttc).all():
            raise ValueError(f"{sid}: non-finite prediction")
        rows.extend(
            {
                "query_id": f"{sid}:{int(a)}",
                "sequence_id": sid,
                "anchor_us": int(a),
                "candidate_ttc": repr(float(c)),
                "control_ttc": repr(float(k)),
            }
            for a, c, k in zip(anchors, candidate_ttc, control_ttc, strict=True)
        )
    expected = int(spec["population"]["expected_queries"])
    if len(rows) != expected:
        raise ValueError(f"FCWD cohort changed: {len(rows)} != {expected}")
    predictions = output / "PREDICTIONS_SEALED.csv"
    _write_csv(
        predictions,
        ["query_id", "sequence_id", "anchor_us", "candidate_ttc", "control_ttc"],
        rows,
    )
    seal = {
        "schema": "phase_ttc_clean_box_boost_fcwd_prediction_seal_v1",
        "status": "SEALED_BEFORE_SCORING",
        "predictions": predictions.name,
        "predictions_sha256": sha256(predictions),
        "queries": len(rows),
        "sequences": list(spec["population"]["sequences"]),
        "protocol_sha256": sha256(protocol),
        "candidate_sha256": sha256(candidate),
        "control_sha256": sha256(control),
        "gt_ttc_opened": False,
        "geometry_compatible": True,
        "window_domain_difference_ms": 25,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "SEAL.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    return seal


def _rte(prediction: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.abs(prediction - truth) / np.abs(truth)


def _summary(prediction: np.ndarray, truth: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    error = _rte(prediction, truth)
    per_sequence = {
        name: float(error[groups == name].mean()) for name in sorted(set(groups.tolist()))
    }
    return {
        "rows": int(len(truth)),
        "per_sequence_rte": per_sequence,
        "macro_rte": float(np.mean(list(per_sequence.values()))),
        "micro_rte": float(error.mean()),
        "median_rte": float(np.median(error)),
        "mae_s": float(np.abs(prediction - truth).mean()),
    }


def score(*, protocol: Path, output: Path, docs: Path) -> dict[str, Any]:
    """Verify the label-free seal, then open FCWD targets and score once."""
    from operational.sota_eval.fcwd_score import interpolate_truth

    spec = json.loads(protocol.read_text(encoding="utf-8"))
    seal_path = output / "SEAL.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    predictions = output / seal["predictions"]
    if (
        seal["protocol_sha256"] != sha256(protocol)
        or sha256(predictions) != seal["predictions_sha256"]
    ):
        raise ValueError("prediction seal verification failed")
    with predictions.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    root = fcwd.fcwd_root()
    truth = np.full(len(rows), np.nan, dtype=np.float64)
    target_hashes: dict[str, str] = {}
    for number in fcwd.SEQUENCES:
        sid = f"FCWD{number}"
        path = root / "sealed_labels" / f"sequence_{number}" / "gt_ttc.csv"
        target_hashes[sid] = sha256(path)
        table = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
        for index, row in enumerate(rows):
            if row["sequence_id"] == sid:
                value, _ = interpolate_truth(table[:, 1], table[:, 4], int(row["anchor_us"]) / 1e6)
                truth[index] = value
    eligible = np.isfinite(truth) & (truth != 0)
    groups = np.asarray([row["sequence_id"] for row in rows])[eligible]
    candidate = np.asarray([float(row["candidate_ttc"]) for row in rows])[eligible]
    control = np.asarray([float(row["control_ttc"]) for row in rows])[eligible]
    y = truth[eligible]
    candidate_summary = _summary(candidate, y, groups)
    control_summary = _summary(control, y, groups)
    delta_by_sequence = {
        name: candidate_summary["per_sequence_rte"][name]
        - control_summary["per_sequence_rte"][name]
        for name in sorted(candidate_summary["per_sequence_rte"])
    }
    result = {
        "schema": "phase_ttc_clean_box_boost_fcwd_transfer_result_v1",
        "status": "COMPLETE_DESCRIPTIVE_DEVELOPMENT_EXPOSED",
        "claim_boundary": spec["claim_boundary"],
        "queries": len(rows),
        "eligible_queries": int(eligible.sum()),
        "candidate": candidate_summary,
        "control": control_summary,
        "candidate_minus_control": {
            "per_sequence_rte": delta_by_sequence,
            "macro_rte": float(np.mean(list(delta_by_sequence.values()))),
        },
        "protocol_sha256": sha256(protocol),
        "seal_sha256": sha256(seal_path),
        "predictions_sha256": sha256(predictions),
        "target_sha256": target_hashes,
        "model_selection_after_score": False,
    }
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "RESULTS.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--docs", type=Path)
    args = parser.parse_args()
    if args.stage == "predict":
        if args.candidate is None or args.control is None:
            parser.error("predict requires --candidate and --control")
        result = predict(
            protocol=args.protocol,
            candidate=args.candidate,
            control=args.control,
            output=args.output,
        )
    else:
        if args.docs is None:
            parser.error("score requires --docs")
        result = score(protocol=args.protocol, output=args.output, docs=args.docs)
    print(json.dumps({"status": result["status"], "queries": result["queries"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
