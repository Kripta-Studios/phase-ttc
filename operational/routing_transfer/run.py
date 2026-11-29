"""Persist the dev32 quality gates and transfer the frozen router to exposed FCWD.

Stages are deliberately separated: ``fit`` reads dev32 only, ``predict`` is label-free and
seals FCWD predictions, and ``score`` verifies the seal before opening FCWD TTC targets.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from operational.phase_geometry import geometry, metrics
from operational.phase_geometry.heads import predict_head
from operational.quality_routing.run import train_gate
from operational.second_benchmark import fcwd
from operational.second_benchmark.run import (
    BOOTSTRAP_DRAWS,
    bootstrap_macro,
    rte,
    sequence_means,
    sha256_file,
    summarize_arm,
)

SOURCE = Path("E:/PHASE_TTC_ROBUST_SCALE_TRAINING")
OUT = Path("artifacts/sota_20261121/routing_transfer")
DOCS = Path("docs/sota_20261121/routing_transfer")
SEEDS = (7, 13, 21)
FOLDS = tuple(range(5))
SETTINGS = {
    "P20": (0, 20),
    "P10": (0, 10),
    "L50_P20": (50_000, 20),
    "L50_P10": (50_000, 10),
}
EXPECTED_GEOMETRY_SHA256 = "019f4611c7704f71af53cf40fb225b182127e3dce0fd5b36bace918f13ff9aa4"
EXPECTED_PREDICTIONS_SHA256 = "ad76c25bc18df0d9be7a6f07bedf405dfc0f0b293a1c87457ec1badf659f9cb6"
BOOTSTRAP_SEED = 20261129

FloatArray = NDArray[np.float64]


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _state_path(source: Path, seed: int, fold: int, arm: str) -> Path:
    return source / "states" / f"seed{seed}" / f"fold{fold}_{arm}.state.pt"


def _anchor(raw: NDArray[Any]) -> NDArray[np.float32]:
    return np.clip(
        geometry.raw_column(raw, "phi_area"),
        -geometry.LEARNED_PHASE_CLIP,
        geometry.LEARNED_PHASE_CLIP,
    ).astype(np.float32)


def save_gate(model: HistGradientBoostingClassifier, path: Path) -> str:
    """Persist one sklearn gate; the enclosing receipt authenticates this pickle before load."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(model, handle, protocol=5)
    return sha256_file(path)


def load_gate(path: Path, expected_sha256: str) -> HistGradientBoostingClassifier:
    """Hash-check then load one locally produced gate."""
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"gate changed after freeze: {path}")
    with path.open("rb") as handle:
        model = pickle.load(handle)  # noqa: S301 - authenticated local artifact
    if not isinstance(model, HistGradientBoostingClassifier):
        raise TypeError(f"unexpected gate type in {path}")
    return model


def phase_ensemble(ttc: NDArray[Any], axis: int | tuple[int, ...]) -> FloatArray:
    """Aggregate valid bounded expert TTCs in benchmark phase."""
    values = np.asarray(ttc, dtype=np.float64)
    return metrics.phase_to_ttc(metrics.ttc_to_phase(values).mean(axis=axis))


def routed_ensemble(
    control_ttc: NDArray[Any], robust_ttc: NDArray[Any], fold_weights: NDArray[Any]
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Average three seeds per fold, mix each fold, then average all five folds in phase."""
    control = np.asarray(control_ttc, dtype=np.float64)
    robust = np.asarray(robust_ttc, dtype=np.float64)
    weight = np.asarray(fold_weights, dtype=np.float64)
    if control.shape != robust.shape or control.ndim != 3 or control.shape[:2] != (5, 3):
        raise ValueError("expert arrays must have shape [5 folds, 3 seeds, N]")
    if weight.shape != (5, control.shape[2]) or not ((weight >= 0) & (weight <= 1)).all():
        raise ValueError("gate weights must have shape [5, N] in [0,1]")
    control_phase = metrics.ttc_to_phase(control).mean(axis=1)
    robust_phase = metrics.ttc_to_phase(robust).mean(axis=1)
    routed_phase = (1.0 - weight) * control_phase + weight * robust_phase
    return (
        metrics.phase_to_ttc(control_phase.mean(axis=0)),
        metrics.phase_to_ttc(robust_phase.mean(axis=0)),
        metrics.phase_to_ttc(routed_phase.mean(axis=0)),
    )


def _load_dev(source: Path) -> tuple[dict[str, NDArray[Any]], dict[str, NDArray[Any]]]:
    geo_path, pred_path = source / "development_geometry.npz", source / "predictions.npz"
    if sha256_file(geo_path) != EXPECTED_GEOMETRY_SHA256:
        raise ValueError("unrecognized development geometry")
    if sha256_file(pred_path) != EXPECTED_PREDICTIONS_SHA256:
        raise ValueError("unrecognized development predictions")
    # Object identifiers are read only after the exact producer hashes are verified.
    with np.load(geo_path, allow_pickle=True) as archive:
        dev = {name: archive[name] for name in archive.files}
    with np.load(pred_path, allow_pickle=True) as archive:
        predictions = {name: archive[name] for name in archive.files}
    if not np.array_equal(dev["sample_token"].astype(str), predictions["sample_token"].astype(str)):
        raise ValueError("development archives are not row aligned")
    return dev, predictions


def fit(source: Path, out: Path, protocol: Path) -> dict[str, Any]:
    """Fit five gates on dev32 clean/jitter rows and freeze a reusable inference bundle."""
    import sklearn
    import torch

    dev, upstream = _load_dev(source)
    folds = np.asarray(upstream["fold"], dtype=np.int64)
    if set(folds.tolist()) != set(FOLDS):
        raise ValueError("development rows do not contain exactly five folds")
    out.mkdir(parents=True, exist_ok=True)
    gate_entries: list[dict[str, Any]] = []
    state_entries: list[dict[str, Any]] = []
    max_gate_reload_gap = 0.0
    max_expert_parity_gap = 0.0
    with threadpool_limits(limits=2):
        for fold in FOLDS:
            train = folds != fold
            held = ~train
            if set(dev["sequence_id"][train].astype(str)) & set(
                dev["sequence_id"][held].astype(str)
            ):
                raise ValueError("a sequence crosses a gate fold")
            gate = train_gate(dev["g_clean"][train], dev["g_train_jitter"][train])
            gate_path = out / "gates" / f"fold{fold}.pickle"
            gate_hash = save_gate(gate, gate_path)
            restored = load_gate(gate_path, gate_hash)
            before = gate.predict_proba(dev["g_clean"][held])[:, 1]
            after = restored.predict_proba(dev["g_clean"][held])[:, 1]
            max_gate_reload_gap = max(max_gate_reload_gap, float(np.max(np.abs(before - after))))
            gate_entries.append(
                {
                    "fold": fold,
                    "path": gate_path.relative_to(out).as_posix(),
                    "sha256": gate_hash,
                    "training_rows_per_class": int(train.sum()),
                    "training_sequences": int(len(set(dev["sequence_id"][train].astype(str)))),
                }
            )
            rows = np.flatnonzero(held)
            for seed_index, seed in enumerate(SEEDS):
                for arm in ("control", "robust"):
                    path = _state_path(source, seed, fold, arm)
                    state = torch.load(path, map_location="cpu", weights_only=True)
                    x = np.asarray(dev["g_clean"][rows], dtype=np.float32)
                    predicted = predict_head(
                        state,
                        x,
                        _anchor(dev["raw_clean"][rows]),
                        np.zeros((len(rows), 2), np.float32),
                    )["ttc"]
                    expected = upstream[f"{arm}_clean"][seed_index, rows]
                    max_expert_parity_gap = max(
                        max_expert_parity_gap, float(np.max(np.abs(predicted - expected)))
                    )
                    state_entries.append(
                        {
                            "fold": fold,
                            "seed": seed,
                            "arm": arm,
                            "path": path.relative_to(source).as_posix(),
                            "sha256": sha256_file(path),
                        }
                    )
    if max_gate_reload_gap != 0.0 or max_expert_parity_gap > 1e-7:
        raise ValueError(
            f"freeze parity failed: gate={max_gate_reload_gap}, expert={max_expert_parity_gap}"
        )
    receipt = {
        "schema": "routing_transfer_bundle_v1",
        "status": "FROZEN_BEFORE_FCWD_SCORES",
        "protocol_sha256": sha256_file(protocol),
        "development_geometry_sha256": EXPECTED_GEOMETRY_SHA256,
        "development_predictions_sha256": EXPECTED_PREDICTIONS_SHA256,
        "source_receipt_sha256": sha256_file(source / "RECEIPT.json"),
        "gates": gate_entries,
        "expert_states": state_entries,
        "gate_reload_max_abs_probability_gap": max_gate_reload_gap,
        "expert_oof_max_abs_ttc_gap": max_expert_parity_gap,
        "versions": {"sklearn": sklearn.__version__, "torch": torch.__version__},
        "fcwd_rows_read": 0,
        "fcwd_targets_read": False,
    }
    (out / "BUNDLE.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def load_bundle(
    source: Path, out: Path, protocol: Path
) -> tuple[list[Any], dict[tuple[int, int, str], Any], dict[str, Any]]:
    """Verify and load every frozen gate and expert state from a bundle receipt."""
    import torch

    receipt = json.loads((out / "BUNDLE.json").read_text(encoding="utf-8"))
    if receipt["protocol_sha256"] != sha256_file(protocol):
        raise ValueError("protocol changed after gate freeze")
    gates = [None] * len(FOLDS)
    for item in receipt["gates"]:
        gates[int(item["fold"])] = load_gate(out / item["path"], item["sha256"])
    states = {}
    for item in receipt["expert_states"]:
        path = source / item["path"]
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"expert state changed after freeze: {path}")
        states[(int(item["fold"]), int(item["seed"]), str(item["arm"]))] = torch.load(
            path, map_location="cpu", weights_only=True
        )
    if any(g is None for g in gates) or len(states) != 30:
        raise ValueError("incomplete frozen bundle")
    return gates, states, receipt


def _predict_block(
    raw: NDArray[Any], gates: list[Any], states: dict[tuple[int, int, str], Any]
) -> dict[str, FloatArray]:
    x = geometry.learned_inputs(raw).astype(np.float32)
    anchor = _anchor(raw)
    width = np.zeros((len(x), 2), dtype=np.float32)
    weights = np.stack([gate.predict_proba(x)[:, 1] for gate in gates])
    expert = {
        arm: np.stack(
            [
                np.stack(
                    [
                        predict_head(states[(fold, seed, arm)], x, anchor, width)["ttc"]
                        for seed in SEEDS
                    ]
                )
                for fold in FOLDS
            ]
        )
        for arm in ("control", "robust")
    }
    control, robust, routed = routed_ensemble(expert["control"], expert["robust"], weights)
    return {
        "control": control,
        "robust": robust,
        "routed": routed,
        "mean_robust_weight": weights.mean(axis=0),
    }


def predict(source: Path, out: Path, protocol: Path) -> dict[str, Any]:
    """Create and seal label-free predictions for all three FCWD sessions."""
    gates, states, receipt = load_bundle(source, out, protocol)
    root = fcwd.fcwd_root()
    meta: list[tuple[str, str, int]] = []
    columns: dict[str, list[float]] = {}
    inputs: list[dict[str, Any]] = []
    for number in fcwd.SEQUENCES:
        sequence = f"FCWD{number}"
        box_path = root / "sealed_labels" / f"sequence_{number}" / "bounding_box.csv"
        event_path = root / "inputs" / f"sequence_{number}" / fcwd.HDF5_NAMES[number]
        table = fcwd.load_boxes(box_path, sequence)
        start, end = fcwd.event_span_us(event_path)
        anchors = fcwd.cohort_anchors(table, start, end)
        meta.extend((f"{sequence}:{int(anchor)}", sequence, int(anchor)) for anchor in anchors)
        inputs.append(
            {
                "sequence_id": sequence,
                "bbox": box_path.relative_to(root).as_posix(),
                "bbox_sha256": sha256_file(box_path),
                "hdf5": event_path.relative_to(root).as_posix(),
                "event_span_us": [start, end],
                "queries": len(anchors),
            }
        )
        for setting, (latency, rate) in SETTINGS.items():
            raw = fcwd.query_geometry(table, anchors, latency, rate).raw
            for arm, values in _predict_block(raw, gates, states).items():
                columns.setdefault(f"{setting}_{arm}", []).extend(values.tolist())
    for name, values in columns.items():
        array = np.asarray(values)
        invalid_ttc = name.endswith(("control", "robust", "routed")) and (
            np.abs(array) < 0.1
        ).any()
        if not np.isfinite(array).all() or invalid_ttc:
            raise ValueError(f"invalid prediction column: {name}")
    path = out / "PREDICTIONS_SEALED.csv"
    names = sorted(columns)
    _write_csv(
        path,
        ["query_id", "sequence_id", "anchor_us", *names],
        [[*row, *[repr(float(columns[name][i])) for name in names]] for i, row in enumerate(meta)],
    )
    seal = {
        "schema": "routing_transfer_fcwd_seal_v1",
        "predictions": path.name,
        "predictions_sha256": sha256_file(path),
        "queries": len(meta),
        "settings": SETTINGS,
        "inputs": inputs,
        "bundle_sha256": sha256_file(out / "BUNDLE.json"),
        "protocol_sha256": receipt["protocol_sha256"],
        "code_sha256": sha256_file(Path(__file__)),
        "aggregation": "3 seeds within fold in phase; gate mix in phase; 5 folds in phase",
        "rgb_blind": True,
        "gt_ttc_opened": False,
    }
    (out / "SEAL.json").write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    return seal


def score(out: Path, docs: Path, protocol: Path) -> dict[str, Any]:
    """Verify the frozen prediction seal, then join FCWD truth and report descriptives."""
    from operational.sota_eval.fcwd_score import interpolate_truth

    seal_path = out / "SEAL.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    predictions = out / seal["predictions"]
    if sha256_file(predictions) != seal["predictions_sha256"]:
        raise ValueError("sealed predictions changed before scoring")
    if seal["protocol_sha256"] != sha256_file(protocol):
        raise ValueError("protocol changed before scoring")
    if seal["bundle_sha256"] != sha256_file(out / "BUNDLE.json"):
        raise ValueError("frozen bundle changed before scoring")
    if seal["code_sha256"] != sha256_file(Path(__file__)):
        raise ValueError("inference/scoring code changed after prediction seal")
    with predictions.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    root = fcwd.fcwd_root()
    sequences = np.asarray([row["sequence_id"] for row in rows])
    anchors = np.asarray([int(row["anchor_us"]) for row in rows], dtype=np.int64)
    truth = np.full(len(rows), np.nan)
    gt_files = {}
    order = [f"FCWD{number}" for number in fcwd.SEQUENCES]
    for number in fcwd.SEQUENCES:
        path = root / "sealed_labels" / f"sequence_{number}" / "gt_ttc.csv"
        table = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
        gt_files[f"FCWD{number}"] = {"sha256": sha256_file(path), "rows": len(table)}
        for i in np.flatnonzero(sequences == f"FCWD{number}"):
            truth[i] = interpolate_truth(table[:, 1], table[:, 4], anchors[i] / 1e6)[0]
    eligible = np.isfinite(truth) & (truth != 0)
    g, s = truth[eligible], sequences[eligible]
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(order), (BOOTSTRAP_DRAWS, len(order))
    )
    conditions = {}
    scored_columns: dict[str, FloatArray] = {}
    for setting in SETTINGS:
        arms = {
            arm: np.asarray([float(row[f"{setting}_{arm}"]) for row in rows])
            for arm in ("control", "robust", "routed")
        }
        weight = np.asarray([float(row[f"{setting}_mean_robust_weight"]) for row in rows])
        scored_columns.update({f"{setting}_{arm}": value for arm, value in arms.items()})
        summaries = {}
        per_sequence = {}
        for arm, values in arms.items():
            summary = summarize_arm(values[eligible], g, s, order)
            summary["phase_mid"] = metrics.summarize(g, values[eligible])
            summaries[arm] = summary
            per_sequence[arm] = sequence_means(rte(values[eligible], g), s, order)
        delta = per_sequence["routed"] - per_sequence["control"]
        conditions[setting] = {
            "eligible_rows": int(eligible.sum()),
            "arms": summaries,
            "routed_minus_control_macro_rte": {
                "point": float(delta.mean()),
                "ci95": bootstrap_macro(delta, draws),
                "per_sequence": dict(zip(order, delta.tolist(), strict=True)),
            },
            "mean_robust_weight": float(weight.mean()),
            "mean_robust_weight_per_sequence": dict(
                zip(order, sequence_means(weight, sequences, order).tolist(), strict=True)
            ),
        }
    payload = {
        "schema": "routing_transfer_fcwd_results_v1",
        "scope": "descriptive exposed FCWD transfer; RGB-blind supplied boxes; no official claim",
        "protocol_sha256": sha256_file(protocol),
        "seal_sha256": sha256_file(seal_path),
        "predictions_sha256": seal["predictions_sha256"],
        "counts": {"queries": len(rows), "eligible": int(eligible.sum()), "sessions": 3},
        "gt_files": gt_files,
        "bootstrap": {
            "unit": "session",
            "draws": BOOTSTRAP_DRAWS,
            "seed": BOOTSTRAP_SEED,
            "note": "three exposed sessions; descriptive only",
        },
        "conditions": conditions,
    }
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "RESULTS.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_csv(
        docs / "SUMMARY.csv",
        [
            "setting",
            "arm",
            "eligible_rows",
            "macro_rte",
            "micro_rte",
            "mae_s",
            "mean_mid",
            "mean_robust_weight",
            "routed_minus_control_macro_rte",
        ],
        [
            [
                setting,
                arm,
                value["eligible_rows"],
                value["arms"][arm]["macro_rte"],
                value["arms"][arm]["micro_rte"],
                value["arms"][arm]["mae_s"],
                value["arms"][arm]["phase_mid"]["mean_MiD"],
                value["mean_robust_weight"],
                value["routed_minus_control_macro_rte"]["point"],
            ]
            for setting, value in conditions.items()
            for arm in ("control", "robust", "routed")
        ],
    )
    _write_csv(
        docs / "PREDICTIONS_SCORED.csv",
        ["query_id", "sequence_id", "anchor_us", "truth_in_support", "eligible", *scored_columns],
        [
            [
                row["query_id"],
                row["sequence_id"],
                row["anchor_us"],
                repr(float(truth[i])),
                int(eligible[i]),
                *[repr(float(v[i])) for v in scored_columns.values()],
            ]
            for i, row in enumerate(rows)
        ],
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "predict", "score"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--docs", type=Path, default=DOCS)
    args = parser.parse_args(argv)
    protocol = args.docs / "PROTOCOL.md"
    if args.stage == "fit":
        result = fit(args.source, args.out, protocol)
    elif args.stage == "predict":
        result = predict(args.source, args.out, protocol)
    else:
        result = score(args.out, args.docs, protocol)
    print(json.dumps(result, indent=2)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

