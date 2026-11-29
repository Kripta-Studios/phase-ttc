"""Run the frozen box-only clean TTC boosting contrast on 32 development sequences."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from operational.box_tolerance.perturb import perturb_histories
from operational.box_tolerance.run import validate_histories
from operational.phase_geometry.geometry import (
    LEARNED_PHASE_CLIP,
    compute_table,
    learned_inputs,
    raw_column,
)
from operational.phase_geometry.heads import fit_head, predict_head
from operational.phase_geometry.metrics import (
    band_index,
    bootstrap_overall,
    json_safe,
    phase_to_ttc,
    row_mid,
    summarize,
    ttc_to_phase,
)
from operational.phase_geometry.weights import band_mass

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 for one file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_frozen_protocol(path: Path, expected_sha256: str) -> dict[str, Any]:
    """Load the preregistration only when its external seal matches."""
    if sha256(path) != expected_sha256.lower():
        raise ValueError("protocol SHA-256 differs")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "FROZEN_BEFORE_SCORING":
        raise ValueError("protocol is not frozen before scoring")
    return value


@dataclass(frozen=True)
class DevelopmentFold:
    """Train/evaluation indices and train-derived official mass for one fold."""

    train_rows: IntArray
    eval_rows: IntArray
    mass: NDArray[np.float32]


def partition_development_fold(
    groups: NDArray[Any],
    folds: NDArray[Any],
    truth: NDArray[Any],
    *,
    development: set[str],
    sealed: set[str],
    fold: int,
) -> DevelopmentFold:
    """Partition one fold after excluding every sealed identity."""
    names = np.asarray(groups).astype(str)
    block = np.asarray(folds, dtype=np.int64)
    if development & sealed or set(names) - development - sealed:
        raise ValueError("partition identities do not match source identities")
    train = np.flatnonzero(np.isin(names, sorted(development)) & (block != fold))
    evaluate = np.flatnonzero(np.isin(names, sorted(development)) & (block == fold))
    if not len(train) or not len(evaluate):
        raise ValueError(f"development fold {fold} is empty")
    if set(names[train]) & set(names[evaluate]) or set(names[train]) & sealed:
        raise ValueError(f"development fold {fold} leaks a group")
    return DevelopmentFold(train, evaluate, band_mass(np.asarray(truth)[train]))


@dataclass(frozen=True)
class BoostModel:
    """A phase regressor exposing signed TTC predictions."""

    estimator: Any

    def predict_ttc(self, x: NDArray[Any]) -> FloatArray:
        return phase_to_ttc(np.asarray(self.estimator.predict(x), dtype=np.float64))


def fit_boost(
    x: NDArray[Any], truth_ttc: NDArray[Any], mass: NDArray[Any], recipe: dict[str, Any]
) -> BoostModel:
    """Fit the frozen conditional-median phase model."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    allowed = {
        "loss",
        "max_iter",
        "learning_rate",
        "max_leaf_nodes",
        "min_samples_leaf",
        "l2_regularization",
        "early_stopping",
        "random_state",
    }
    parameters = {key: recipe[key] for key in allowed}
    estimator = HistGradientBoostingRegressor(**parameters)
    estimator.fit(
        np.asarray(x, dtype=np.float32),
        ttc_to_phase(np.asarray(truth_ttc, dtype=np.float64)),
        sample_weight=np.asarray(mass, dtype=np.float64),
    )
    return BoostModel(estimator)


def _load_npz_without_targets(path: Path) -> dict[str, NDArray[Any]]:
    requested = ("sample_token", "group_id", "fold")
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in requested}


def _partition(path: Path) -> tuple[set[str], set[str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    development = set(map(str, value["development_sequence_ids"]))
    sealed = set(map(str, value["sealed_sequence_ids"]))
    if len(development) != 32 or len(sealed) != 8 or development & sealed:
        raise ValueError("expected disjoint 32 development / 8 sealed identities")
    return development, sealed


def _development_inputs(
    source: Path, data_path: Path, annotation_path: Path, development: set[str], sealed: set[str]
) -> tuple[dict[str, NDArray[Any]], FloatArray]:
    compact = _load_npz_without_targets(source)
    source_groups = compact["group_id"].astype(str)
    if set(source_groups.tolist()) != development | sealed:
        raise ValueError("compact source identity set differs from frozen partition")
    keep = np.isin(source_groups, sorted(development))
    arrays = {key: value[keep] for key, value in compact.items()}
    tokens = arrays["sample_token"].astype(str)
    columns = [
        "sample_token",
        "sequence_id",
        "track_id",
        "timestamp_us",
        "frame_timestamps_us",
        "boxes_xyxy",
    ]
    frame = pd.read_parquet(
        data_path, columns=columns, filters=[("sequence_id", "in", sorted(development))]
    )
    targets = pd.read_parquet(
        annotation_path,
        columns=["sample_token", "sequence_id", "ttc"],
        filters=[("sequence_id", "in", sorted(development))],
    )
    if set(frame["sequence_id"].astype(str)) != development:
        raise ValueError("data parquet filter did not yield exactly development identities")
    if set(targets["sequence_id"].astype(str)) != development:
        raise ValueError("annotation filter did not yield exactly development identities")
    frame = frame.set_index("sample_token").loc[tokens].reset_index()
    targets = targets.set_index("sample_token").loc[tokens]
    if not np.array_equal(frame["sequence_id"].to_numpy(str), arrays["group_id"].astype(str)):
        raise ValueError("development data order differs from compact source")
    truth = targets["ttc"].to_numpy(np.float64)
    sequences = frame["sequence_id"].astype(str).tolist()
    tracks = frame["track_id"].astype(str).tolist()
    row_times = frame["timestamp_us"].to_numpy(np.int64)
    histories_t = [np.asarray(value, dtype=np.int64) for value in frame["frame_timestamps_us"]]
    histories_b = [np.stack(value).astype(np.float64) for value in frame["boxes_xyxy"]]
    validate_histories(row_times, histories_t, histories_b)
    clean_raw, disagreements = compute_table(
        sequences, tracks, row_times, cast(Any, histories_t), cast(Any, histories_b)
    )
    if disagreements:
        raise ValueError("development clean repeated physical boxes disagree")
    jitter_boxes = perturb_histories(
        sequences,
        tracks,
        histories_t,
        histories_b,
        family="independent_frame",
        level=0.05,
        seed=20261129,
    )
    jitter_raw, jitter_disagreements = compute_table(
        sequences, tracks, row_times, cast(Any, histories_t), cast(Any, jitter_boxes)
    )
    if jitter_disagreements:
        raise ValueError("jittered repeated physical boxes disagree")
    arrays["clean_g"] = learned_inputs(clean_raw)
    arrays["clean_anchor"] = np.clip(
        raw_column(clean_raw, "phi_area"), -LEARNED_PHASE_CLIP, LEARNED_PHASE_CLIP
    )
    arrays["jitter5_g"] = learned_inputs(jitter_raw)
    arrays["jitter5_anchor"] = np.clip(
        raw_column(jitter_raw, "phi_area"), -LEARNED_PHASE_CLIP, LEARNED_PHASE_CLIP
    )
    return arrays, truth


def _arm(truth: FloatArray, prediction: FloatArray) -> dict[str, Any]:
    return summarize(truth, prediction)


def _paired(
    truth: FloatArray, candidate: FloatArray, control: FloatArray, groups: NDArray[Any]
) -> dict[str, Any]:
    return bootstrap_overall(
        row_mid(truth, candidate) - row_mid(truth, control),
        band_index(truth),
        groups,
        replicates=10_000,
        seed=20261129,
    )


def execute(
    *,
    protocol: dict[str, Any],
    source: Path,
    partition: Path,
    data_path: Path,
    annotation_path: Path,
) -> tuple[dict[str, Any], dict[str, FloatArray]]:
    """Fit both arms and evaluate clean plus the frozen secondary perturbation."""
    import sklearn
    import torch

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    torch.set_num_threads(2)
    development, sealed = _partition(partition)
    arrays, truth = _development_inputs(source, data_path, annotation_path, development, sealed)
    groups = arrays["group_id"].astype(str)
    folds = np.asarray(arrays["fold"], dtype=np.int64)
    predictions = {
        name: np.full(len(truth), np.nan, dtype=np.float64)
        for name in ("clean_candidate", "clean_control", "jitter5_candidate", "jitter5_control")
    }
    fold_records: list[dict[str, Any]] = []
    for fold in protocol["population"]["folds"]:
        split = partition_development_fold(
            groups,
            folds,
            truth,
            development=development,
            sealed=sealed,
            fold=int(fold),
        )
        candidate = fit_boost(
            arrays["clean_g"][split.train_rows],
            truth[split.train_rows],
            split.mass,
            protocol["candidate"],
        )
        width = np.zeros((len(split.train_rows), 2), dtype=np.float32)
        control = fit_head(
            arrays["clean_g"][split.train_rows],
            arrays["clean_anchor"][split.train_rows],
            width,
            ttc_to_phase(truth[split.train_rows]).astype(np.float32),
            split.mass,
            seed=int(protocol["control"]["seed"]),
        )
        eval_width = np.zeros((len(split.eval_rows), 2), dtype=np.float32)
        for condition in ("clean", "jitter5"):
            rows = split.eval_rows
            predictions[f"{condition}_candidate"][rows] = candidate.predict_ttc(
                arrays[f"{condition}_g"][rows]
            )
            predictions[f"{condition}_control"][rows] = predict_head(
                control.state_dict,
                arrays[f"{condition}_g"][rows],
                arrays[f"{condition}_anchor"][rows],
                eval_width,
            )["ttc"]
        fold_records.append(
            {
                "fold": int(fold),
                "train_rows": int(len(split.train_rows)),
                "eval_rows": int(len(split.eval_rows)),
                "train_sequences": int(len(set(groups[split.train_rows]))),
                "eval_sequences": int(len(set(groups[split.eval_rows]))),
                "control_updates": control.updates,
                "control_fit_seconds": control.seconds,
            }
        )
    if any(not np.isfinite(value).all() for value in predictions.values()):
        raise RuntimeError("OOF prediction coverage is incomplete")
    conditions: dict[str, Any] = {}
    for condition in ("clean", "jitter5"):
        candidate = predictions[f"{condition}_candidate"]
        control = predictions[f"{condition}_control"]
        conditions[condition] = {
            "candidate": _arm(truth, candidate),
            "control": _arm(truth, control),
            "candidate_minus_control": _paired(truth, candidate, control, groups),
        }
    clean_delta = conditions["clean"]["candidate_minus_control"]
    return (
        {
            "schema": "phase_ttc_clean_box_boost_results_v1",
            "status": "COMPLETE",
            "claim": "BOX_ONLY_INTERNAL_DEVELOPMENT_CONTRAST",
            "population": {
                "rows": len(truth),
                "sequences": len(development),
                "folds": 5,
                "identity_manifest_sequences_read": len(development | sealed),
                "feature_sequences_materialized": len(development),
                "sealed_feature_rows_materialized": 0,
                "sealed_label_rows_read": 0,
                "sealed_rows_fit_predicted_or_scored": 0,
            },
            "conditions": conditions,
            "folds": fold_records,
            "decision": {
                "clean_candidate_improves": bool(clean_delta["point"] < 0),
                "clean_ci95_excludes_zero": bool(clean_delta["ci95_high"] < 0),
                "promote_over_rgb_winner": False,
            },
            "runtime": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "sklearn": sklearn.__version__,
                "torch": torch.__version__,
                "gpu_used": False,
                "threads": 2,
            },
        },
        predictions,
    )


def _report(result: dict[str, Any]) -> str:
    clean = result["conditions"]["clean"]
    jitter = result["conditions"]["jitter5"]
    decision = result["decision"]
    verdict = (
        "mejora real interna"
        if decision["clean_ci95_excludes_zero"]
        else "resultado negativo o inconcluso"
    )

    def row(label: str, value: dict[str, Any]) -> str:
        candidate = value["candidate"]
        control = value["control"]
        delta = value["candidate_minus_control"]
        invalids = f"{int(candidate['invalid_mid'])}/{int(control['invalid_mid'])}"
        interval = f"{delta['point']:.4f} [{delta['ci95_low']:.4f}, {delta['ci95_high']:.4f}]"
        return (
            f"| {label} | {candidate['overall_MiD']:.4f} | {control['overall_MiD']:.4f} "
            f"| {interval} | {invalids} |"
        )

    return "\n".join(
        [
            "# Boosting causal de cajas · resultado",
            "",
            f"Veredicto: **{verdict}**. Comparación caja-con-caja sobre 32 secuencias "
            "de desarrollo; no compara ni desplaza al ganador RGB.",
            "",
            "| Condición | Boost MiD | Control MiD | Δ boost−control [IC 95 %] "
            "| Invalids boost/control |",
            "|---|---:|---:|---:|---:|",
            row("Limpia", clean),
            row("Jitter 5 %", jitter),
            "",
            "Los pesos por banda se derivaron dentro de cada train fold. Se leyó el manifiesto "
            "de identidades TRAIN40 para aplicar la partición, pero las variables geométricas "
            "y etiquetas se materializaron sólo tras filtrar dev32. Cero filas selladas entraron "
            "en features, etiquetas, ajuste, predicción o scoring. No hubo búsqueda de "
            "hiperparámetros ni lectura de RGB, eventos o cachés de productor.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    args = parser.parse_args()
    started = time.time()
    protocol = load_frozen_protocol(args.protocol, args.protocol_sha256)
    result, predictions = execute(
        protocol=protocol,
        source=args.source,
        partition=args.partition,
        data_path=args.train_data,
        annotation_path=args.annotations,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.docs.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "OOF_PREDICTIONS.npz"
    np.savez_compressed(predictions_path, **predictions)  # pyright: ignore[reportArgumentType]
    result.update(
        {
            "protocol_sha256": sha256(args.protocol),
            "source_sha256": sha256(args.source),
            "partition_sha256": sha256(args.partition),
            "train_data_sha256": sha256(args.train_data),
            "annotations_sha256": sha256(args.annotations),
            "predictions_sha256": sha256(predictions_path),
            "elapsed_seconds": time.time() - started,
        }
    )
    result_path = args.docs / "RESULTS.json"
    result_path.write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_path = args.docs / "REPORT.md"
    report_path.write_text(_report(result), encoding="utf-8")
    receipt = {
        "schema": "phase_ttc_clean_box_boost_receipt_v1",
        "status": "COMPLETE",
        "results_sha256": sha256(result_path),
        "report_sha256": sha256(report_path),
        "predictions_sha256": sha256(predictions_path),
        "protocol_sha256": sha256(args.protocol),
        "identity_manifest_scope_sequences": 40,
        "sealed_feature_rows_materialized": 0,
        "sealed_label_rows_read": 0,
        "sealed_rows_fit_predicted_or_scored": 0,
    }
    (args.docs / "RUN_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": result["status"], "decision": result["decision"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
