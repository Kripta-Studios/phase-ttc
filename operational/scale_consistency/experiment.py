"""Prepare label-isolated dev32 features, then run the frozen OOF experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import SGDRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from operational.phase_geometry.metrics import (
    MAX_PHASE,
    MIN_PHASE,
    band_index,
    phase_to_ttc,
    row_mid,
    summarize,
    ttc_to_phase,
)
from operational.scale_consistency.data import load_dev_rows
from operational.scale_consistency.features import condition_features
from operational.scale_consistency.metrics import assigned_folds, simultaneous_bootstrap

PRIMARY_SEEDS = (7, 13, 21)
SENSITIVITY_SEED = 37
JITTER_SEED = 20261129
BOOTSTRAP_SEED = 20261129
SENSITIVITY_BOOTSTRAP_SEED = 20261237
CONDITIONS = ("clean", "jitter")
ARMS = ("DIRECT", "ROBUST_HARD", "HYBRID_SC")


def _unicode(values: Sequence[str]) -> NDArray[np.str_]:
    """Return a pickle-free NumPy string array for sealed NPZ artifacts."""

    return np.asarray(values, dtype=np.str_)


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _code_paths() -> list[Path]:
    root = Path(__file__).parent
    names = ("data.py", "features.py", "inverse.py", "metrics.py", "experiment.py")
    return [root / name for name in names]


def prepare(dataset_root: Path, partition: Path, protocol: Path, work: Path) -> dict[str, Any]:
    """Materialize clean/jitter observables before any target column is read."""

    work.mkdir(parents=True, exist_ok=True)
    inputs = load_dev_rows(dataset_root, partition, targets=False)
    if inputs["sequence_id"].nunique() != 32:
        raise ValueError("scale-consistency preparation requires exactly dev32")
    clean = condition_features(inputs, jitter_seed=None)
    jitter = condition_features(inputs, jitter_seed=JITTER_SEED)
    arrays: dict[str, NDArray[Any]] = {
        "sample_token": _unicode(inputs["sample_token"].astype(str).tolist()),
        "sequence_id": _unicode(inputs["sequence_id"].astype(str).tolist()),
    }
    for condition, block in (("clean", clean), ("jitter", jitter)):
        arrays.update({f"{condition}_{name}": value for name, value in block.items()})
    path = work / "INPUTS.npz"
    np.savez_compressed(path, **arrays)
    partition_payload = json.loads(partition.read_text(encoding="utf-8"))
    observed = set(arrays["sequence_id"].astype(str))
    sealed = set(map(str, partition_payload["sealed_sequence_ids"]))
    receipt = {
        "schema": "phase_scale_consistency_inputs_v1",
        "status": "COMPLETE_LABEL_ISOLATED",
        "rows": len(inputs),
        "sequences": len(observed),
        "development_ids": sorted(observed),
        "sealed_intersection": sorted(observed & sealed),
        "targets_read": False,
        "parquet_predicate": "sequence_id in development_sequence_ids",
        "partition_sha256": _sha(partition),
        "protocol_sha256": _sha(protocol),
        "source_data_sha256": _sha(dataset_root / "data/train.parquet"),
        "source_hash_scope": "full parquet byte stream; not row-filtered",
        "reserved_rows_materialized": False,
        "strict_reserved_byte_seal_preserved": False,
        "code_sha256": {path.name: _sha(path) for path in _code_paths()},
        "inputs_sha256": _sha(path),
        "jitter_seed": JITTER_SEED,
    }
    if receipt["sealed_intersection"]:
        raise ValueError("sealed identity reached prepared inputs")
    (work / "INPUT_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return receipt


def _load_inputs(work: Path, protocol: Path) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    receipt = json.loads((work / "INPUT_RECEIPT.json").read_text(encoding="utf-8"))
    if (
        receipt.get("status") != "COMPLETE_LABEL_ISOLATED"
        or receipt.get("targets_read") is not False
        or receipt.get("sealed_intersection") != []
        or receipt.get("protocol_sha256") != _sha(protocol)
        or receipt.get("inputs_sha256") != _sha(work / "INPUTS.npz")
        or receipt.get("code_sha256") != {path.name: _sha(path) for path in _code_paths()}
    ):
        raise ValueError("prepared input seal differs from frozen protocol/code")
    with np.load(work / "INPUTS.npz", allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}, receipt


def _direct_oof(
    clean_x: NDArray[np.float32],
    jitter_x: NDArray[np.float32],
    target_phase: NDArray[np.float64],
    groups: NDArray[Any],
    seeds: tuple[int, ...],
) -> dict[str, NDArray[np.float64]]:
    predictions = {
        condition: np.full((len(seeds), len(groups)), np.nan, dtype=np.float64)
        for condition in CONDITIONS
    }
    names = np.asarray(groups).astype(str)
    for seed_index, seed in enumerate(seeds):
        assignment = assigned_folds(names.tolist(), seed=seed)
        fold_vector = np.asarray([assignment[name] for name in names], dtype=np.int8)
        for fold in range(5):
            train, held = fold_vector != fold, fold_vector == fold
            if set(names[train]) & set(names[held]):
                raise RuntimeError("OOF sequence leakage")
            model = make_pipeline(
                StandardScaler(),
                SGDRegressor(
                    loss="huber",
                    epsilon=0.1,
                    penalty="l2",
                    alpha=1e-4,
                    max_iter=5000,
                    tol=1e-7,
                    learning_rate="adaptive",
                    eta0=0.01,
                    average=True,
                    random_state=seed,
                ),
            )
            model.fit(clean_x[train], target_phase[train])
            predictions["clean"][seed_index, held] = model.predict(clean_x[held])
            predictions["jitter"][seed_index, held] = model.predict(jitter_x[held])
    if not all(np.isfinite(value).all() for value in predictions.values()):
        raise RuntimeError("OOF direct prediction coverage differs")
    return predictions


def _arm_phases(
    direct: NDArray[np.float64],
    inverse: NDArray[np.float64],
    gate: NDArray[np.float64],
    valid: NDArray[np.bool_],
) -> dict[str, NDArray[np.float64]]:
    inverse_stack = np.broadcast_to(inverse, direct.shape)
    gate_stack = np.broadcast_to(gate, direct.shape)
    valid_stack = np.broadcast_to(valid, direct.shape)
    return {
        "DIRECT": np.clip(direct, MIN_PHASE, MAX_PHASE),
        "ROBUST_HARD": np.clip(np.where(valid_stack, inverse_stack, direct), MIN_PHASE, MAX_PHASE),
        "HYBRID_SC": np.clip(
            gate_stack * inverse_stack + (1.0 - gate_stack) * direct,
            MIN_PHASE,
            MAX_PHASE,
        ),
    }


def _evaluate(
    truth: NDArray[np.float64],
    groups: NDArray[Any],
    blocks: dict[str, dict[str, NDArray[np.float64]]],
    *,
    bootstrap_seed: int,
) -> dict[str, Any]:
    bands = band_index(truth)
    summaries: dict[str, Any] = {}
    mids: dict[str, dict[str, NDArray[np.float64]]] = {}
    for condition in CONDITIONS:
        summaries[condition], mids[condition] = {}, {}
        for arm in ARMS:
            prediction = blocks[condition][arm]
            if not np.isfinite(prediction).all() or np.any(np.abs(prediction) < 0.1):
                raise ValueError(f"{condition}/{arm}: coverage gate failed")
            summaries[condition][arm] = summarize(truth, prediction)
            mids[condition][arm] = row_mid(truth, prediction)
            if not np.isfinite(mids[condition][arm][bands >= 0]).all():
                raise ValueError(f"{condition}/{arm}: MiD support is nonfinite")
    differences = {
        "direct_clean": mids["clean"]["HYBRID_SC"] - mids["clean"]["DIRECT"],
        "robust_clean": mids["clean"]["HYBRID_SC"] - mids["clean"]["ROBUST_HARD"],
        "direct_jitter": mids["jitter"]["HYBRID_SC"] - mids["jitter"]["DIRECT"],
        "robust_jitter": mids["jitter"]["HYBRID_SC"] - mids["jitter"]["ROBUST_HARD"],
    }
    return {
        "summaries": summaries,
        "simultaneous_bootstrap": simultaneous_bootstrap(
            differences, bands, groups, seed=bootstrap_seed, replicates=20_000
        ),
    }


def _prediction_diagnostics(
    truth: NDArray[np.float64], prediction: NDArray[np.float64]
) -> dict[str, Any]:
    """Return preregistered descriptive errors and phase-boundary clipping counts."""

    absolute = np.abs(prediction - truth)
    relative = absolute / np.maximum(np.abs(truth), 0.1)
    phase = ttc_to_phase(prediction)
    return {
        "mae_seconds": float(np.mean(absolute)),
        "median_absolute_error_seconds": float(np.median(absolute)),
        "median_relative_error": float(np.median(relative)),
        "phase_clipped_min": int(np.sum(np.isclose(phase, MIN_PHASE, rtol=0.0, atol=1e-12))),
        "phase_clipped_max": int(np.sum(np.isclose(phase, MAX_PHASE, rtol=0.0, atol=1e-12))),
    }


def _write_report(result: dict[str, Any], path: Path) -> None:
    """Render a compact report directly from the machine-readable result."""

    primary = result["primary"]
    bootstrap = primary["simultaneous_bootstrap"]
    lines = [
        "# Scale Consistency — resultado dev32",
        "",
        f"Estado: **{result['status']}**. Este follow-up es exploratorio; "
        "WP6 conserva la jerarquía primaria.",
        "No se materializaron filas ni columnas de la reserva, FCWD o Test12. Sin embargo, "
        "el hash de procedencia leyó los bytes completos de ambos Parquet de train; por ello "
        "no se afirma un sellado estricto a nivel de bytes.",
        "",
        "## Decisión preregistrada",
        "",
        f"Gate global: **{'PASS' if bootstrap['passed'] else 'FAIL'}**. "
        "Cada contraste exige límite superior unilateral 98,75 % < 0.",
        "",
        "| Contraste HYBRID_SC − comparador | Delta MiD | Superior 98,75 % | Pasa |",
        "|---|---:|---:|:---:|",
    ]
    for name, value in bootstrap["contrasts"].items():
        upper = value["upper_one_sided_98_75"]
        lines.append(
            f"| {name} | {value['point']:.6f} | {upper:.6f} | {'sí' if upper < 0 else 'no'} |"
        )
    lines.extend(
        [
            "",
            "## MiD oficial",
            "",
            "| Condición | Brazo | Overall MiD | FR (%) | MAE (s) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for condition in CONDITIONS:
        for arm in ARMS:
            summary = primary["summaries"][condition][arm]
            diagnostic = result["prediction_diagnostics"][condition][arm]
            lines.append(
                f"| {condition} | {arm} | {summary['overall_MiD']:.6f} | "
                f"{summary['failed_rate']:.3f} | {diagnostic['mae_seconds']:.6f} |"
            )
    lines.extend(
        [
            "",
            "## Cobertura y consistencia",
            "",
            f"Filas: {result['rows']}; secuencias: {result['sequences']}.",
        ]
    )
    for condition in CONDITIONS:
        coverage = result["coverage"][condition]
        lines.append(
            f"- {condition}: inversa válida {coverage['inverse_valid']}/{coverage['rows']}; "
            f"q medio {coverage['gate_mean']:.6f}; q>0 en {coverage['gate_nonzero']} filas."
        )
    if result["sensitivity37"] is None:
        lines.extend(["", "La sensibilidad seed 37 no se ejecutó porque el gate primario no pasó."])
    else:
        passed = result["sensitivity37"]["simultaneous_bootstrap"]["passed"]
        lines.extend(["", f"Sensibilidad seed 37: **{'PASS' if passed else 'FAIL'}**."])
    lines.extend(
        [
            "",
            "## Alcance de la evidencia",
            "",
            "El jitter log-escala de este protocolo es 3 %, menor que el 5 % usado en otros "
            "estudios del proyecto; sus magnitudes de robustez no son directamente comparables.",
            "DIRECT y ROBUST_HARD son controles internos OOF sobre la misma cohorte dev32. "
            "Son evidencia más débil que un comparador y una cohorte independientes.",
            "",
            "Los hashes de protocolo, inputs, predicciones y fuentes constan en "
            "`RESULTS.json` y `INPUT_RECEIPT.json`.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def score(
    dataset_root: Path, partition: Path, protocol: Path, work: Path, docs: Path
) -> dict[str, Any]:
    """Open filtered dev32 targets after the input seal, train OOF heads and score."""

    arrays, receipt = _load_inputs(work, protocol)
    targets = load_dev_rows(dataset_root, partition, targets=True)
    if targets["sample_token"].duplicated().any():
        raise ValueError("dev32 target tokens are not unique")
    lookup = targets.set_index("sample_token")
    tokens = arrays["sample_token"].astype(str)
    if set(tokens) != set(lookup.index.astype(str)):
        raise ValueError("input and target dev32 token sets differ")
    truth = lookup.loc[tokens, "ttc"].to_numpy(np.float64)
    target_phase = ttc_to_phase(truth)
    groups = arrays["sequence_id"].astype(str)
    direct = _direct_oof(
        arrays["clean_direct_x"], arrays["jitter_direct_x"], target_phase, groups, PRIMARY_SEEDS
    )
    phase_seeds: dict[str, dict[str, NDArray[np.float64]]] = {}
    predictions: dict[str, dict[str, NDArray[np.float64]]] = {}
    for condition in CONDITIONS:
        phase_seeds[condition] = _arm_phases(
            direct[condition],
            arrays[f"{condition}_inverse_phi"],
            arrays[f"{condition}_gate"],
            arrays[f"{condition}_inverse_valid"],
        )
        predictions[condition] = {
            arm: phase_to_ttc(np.mean(phase_seeds[condition][arm], axis=0)) for arm in ARMS
        }
    primary = _evaluate(truth, groups, predictions, bootstrap_seed=BOOTSTRAP_SEED)
    sensitivity: dict[str, Any] | None = None
    sensitivity_predictions: dict[str, dict[str, NDArray[np.float64]]] | None = None
    if primary["simultaneous_bootstrap"]["passed"]:
        direct37 = _direct_oof(
            arrays["clean_direct_x"],
            arrays["jitter_direct_x"],
            target_phase,
            groups,
            (SENSITIVITY_SEED,),
        )
        sensitivity_predictions = {}
        for condition in CONDITIONS:
            phases = _arm_phases(
                direct37[condition],
                arrays[f"{condition}_inverse_phi"],
                arrays[f"{condition}_gate"],
                arrays[f"{condition}_inverse_valid"],
            )
            sensitivity_predictions[condition] = {
                arm: phase_to_ttc(value[0]) for arm, value in phases.items()
            }
        sensitivity = _evaluate(
            truth, groups, sensitivity_predictions, bootstrap_seed=SENSITIVITY_BOOTSTRAP_SEED
        )
    docs.mkdir(parents=True, exist_ok=True)
    output_arrays: dict[str, NDArray[Any]] = {
        "sample_token": tokens,
        "sequence_id": groups,
        "truth_ttc": truth,
    }
    for condition in CONDITIONS:
        for arm in ARMS:
            output_arrays[f"primary_{condition}_{arm}"] = predictions[condition][arm]
            if sensitivity_predictions is not None:
                output_arrays[f"sensitivity37_{condition}_{arm}"] = sensitivity_predictions[
                    condition
                ][arm]
        for diagnostic in (
            "inverse_valid",
            "gate",
            "frames",
            "fit_residual",
            "lag_dispersion",
            "axis_dispersion",
            "direction_consistency",
        ):
            output_arrays[f"{condition}_{diagnostic}"] = arrays[f"{condition}_{diagnostic}"]
    prediction_path = docs / "PREDICTIONS.npz"
    np.savez_compressed(prediction_path, **output_arrays)
    result = {
        "schema": "phase_scale_consistency_results_v1",
        "status": "COMPLETE_EXPLORATORY_DEV32",
        "hierarchy": "WP6 robustness is primary; WP3 is exploratory",
        "rows": len(truth),
        "sequences": len(set(groups)),
        "reserved_rows_materialized": False,
        "full_train_parquet_byte_hashes_read": True,
        "strict_reserved_byte_seal_preserved": False,
        "fcwd_opened": False,
        "test_opened": False,
        "protocol_sha256": _sha(protocol),
        "input_receipt_sha256": _sha(work / "INPUT_RECEIPT.json"),
        "predictions_sha256": _sha(prediction_path),
        "primary_seeds": list(PRIMARY_SEEDS),
        "primary": primary,
        "sensitivity37": sensitivity,
        "prediction_diagnostics": {
            condition: {
                arm: _prediction_diagnostics(truth, predictions[condition][arm]) for arm in ARMS
            }
            for condition in CONDITIONS
        },
        "coverage": {
            condition: {
                "inverse_valid": int(arrays[f"{condition}_inverse_valid"].sum()),
                "rows": len(truth),
                "gate_mean": float(arrays[f"{condition}_gate"].mean()),
                "gate_nonzero": int((arrays[f"{condition}_gate"] > 0).sum()),
                "gate_quantiles": [
                    float(value)
                    for value in np.quantile(
                        arrays[f"{condition}_gate"], [0.0, 0.25, 0.5, 0.75, 1.0]
                    )
                ],
            }
            for condition in CONDITIONS
        },
        "source_annotations_sha256": _sha(dataset_root / "annotations/train.parquet"),
        "input_receipt": receipt,
    }
    (docs / "RESULTS.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _write_report(result, docs / "REPORT.md")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "score"):
        command = sub.add_parser(name)
        command.add_argument("--dataset-root", type=Path, required=True)
        command.add_argument("--partition", type=Path, required=True)
        command.add_argument("--protocol", type=Path, required=True)
        command.add_argument("--work", type=Path, required=True)
        if name == "score":
            command.add_argument("--docs", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.dataset_root, args.partition, args.protocol, args.work)
    else:
        result = score(args.dataset_root, args.partition, args.protocol, args.work, args.docs)
    print(json.dumps(result, indent=2, sort_keys=True)[:12_000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
