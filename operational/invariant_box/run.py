"""Execute the frozen dev32 invariant-box boosting experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from operational.box_tolerance.perturb import perturb_histories
from operational.box_tolerance.run import validate_histories
from operational.clean_ttc_boost.run import BoostModel, fit_boost
from operational.invariant_box.features import INVARIANT_FIELDS, compute_invariant_table
from operational.phase_geometry.metrics import (
    band_index,
    bootstrap_overall,
    json_safe,
    row_mid,
    summarize,
)
from operational.phase_geometry.weights import band_mass

FloatArray = NDArray[np.float64]
JITTER_TRAIN_SEED = 2026112901
JITTER_EVAL_SEED = 2026112902
BOOTSTRAP_SEED = 2026112903
JITTER_CV = 0.05


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_protocol(path: Path, expected_hash: str) -> dict[str, Any]:
    if sha256(path) != expected_hash.lower():
        raise ValueError("protocol SHA-256 differs from the external freeze")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "FROZEN_BEFORE_METRICS_OR_MODEL_FIT":
        raise ValueError("protocol is not frozen")
    return value


def load_partition(path: Path) -> tuple[set[str], set[str]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    development = set(map(str, value["development_sequence_ids"]))
    sealed = set(map(str, value["sealed_sequence_ids"]))
    if len(development) != 32 or len(sealed) != 8 or development & sealed:
        raise ValueError("expected disjoint dev32 / sealed8 partition")
    return development, sealed


def fold_index(groups: NDArray[Any], path: Path, development: set[str]) -> NDArray[np.int64]:
    value = json.loads(path.read_text(encoding="utf-8"))
    mapping: dict[str, int] = {}
    for fold in range(5):
        for sequence in set(map(str, value["outer_design"][f"fold_{fold}"])) & development:
            if sequence in mapping:
                raise ValueError("development sequence occurs in multiple folds")
            mapping[sequence] = fold
    if set(mapping) != development:
        raise ValueError("outer folds do not cover exactly dev32")
    result = np.asarray([mapping[str(group)] for group in groups], dtype=np.int64)
    return result


def load_cache(path: Path, protocol: dict[str, Any]) -> dict[str, NDArray[Any]]:
    if sha256(path) != protocol["source"]["development_geometry_sha256"]:
        raise ValueError("development geometry cache hash differs")
    required = {
        "sample_token",
        "sequence_id",
        "target_ttc",
        "g_clean",
        "g_train_jitter",
        "g_eval_jitter",
    }
    # This authenticated historical cache encoded at least one identity vector as
    # dtype=object. Its frozen SHA-256 is checked above before pickle is enabled.
    with np.load(path, allow_pickle=True) as archive:  # noqa: S301
        if not required <= set(archive.files):
            raise ValueError(f"development cache lacks {sorted(required - set(archive.files))}")
        # The historical cache also contains an unused object-typed track_id field.
        # Read only the numeric/string arrays needed by this experiment.
        arrays = {name: archive[name] for name in required}
    if len(arrays["target_ttc"]) != int(protocol["population"]["rows_expected"]):
        raise ValueError("development cache row count differs")
    return arrays


def materialize_invariant_features(
    *,
    data_path: Path,
    development: set[str],
    sealed: set[str],
    cache: dict[str, NDArray[Any]],
    output: Path,
) -> dict[str, NDArray[np.float32]]:
    """Filter parquet first, align to the dev cache, perturb boxes, then compute actual cues."""
    tokens = cache["sample_token"].astype(str)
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
    identities = set(frame["sequence_id"].astype(str))
    if identities != development or identities & sealed:
        raise ValueError("filtered parquet did not materialize exactly dev32")
    if frame["sample_token"].duplicated().any():
        raise ValueError("filtered parquet tokens are not unique")
    frame = frame.set_index("sample_token").loc[tokens].reset_index()
    if not np.array_equal(frame["sequence_id"].to_numpy(str), cache["sequence_id"].astype(str)):
        raise ValueError("filtered parquet order differs from development cache")
    sequences = frame["sequence_id"].astype(str).tolist()
    tracks = frame["track_id"].astype(str).tolist()
    row_times = frame["timestamp_us"].to_numpy(np.int64)
    histories_t = [np.asarray(value, dtype=np.int64) for value in frame["frame_timestamps_us"]]
    clean_boxes = [np.stack(value).astype(np.float64) for value in frame["boxes_xyxy"]]
    validate_histories(row_times, histories_t, clean_boxes)
    boxes_by_condition = {
        "clean": clean_boxes,
        "train_jitter": perturb_histories(
            sequences,
            tracks,
            histories_t,
            clean_boxes,
            family="independent_frame",
            level=JITTER_CV,
            seed=JITTER_TRAIN_SEED,
        ),
        "eval_jitter": perturb_histories(
            sequences,
            tracks,
            histories_t,
            clean_boxes,
            family="independent_frame",
            level=JITTER_CV,
            seed=JITTER_EVAL_SEED,
        ),
    }
    tables: dict[str, NDArray[np.float32]] = {}
    for condition, boxes in boxes_by_condition.items():
        table, disagreements = compute_invariant_table(
            sequences, tracks, row_times, cast(Any, histories_t), cast(Any, boxes)
        )
        if disagreements:
            raise ValueError(f"{condition} has {disagreements} repeated-frame disagreements")
        tables[condition] = table
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, sample_token=tokens, **tables)  # pyright: ignore[reportArgumentType]
    return tables


def paired_mid(
    truth: FloatArray, candidate: FloatArray, control: FloatArray, groups: NDArray[Any]
) -> dict[str, Any]:
    return bootstrap_overall(
        row_mid(truth, candidate) - row_mid(truth, control),
        band_index(truth),
        groups,
        replicates=10_000,
        seed=BOOTSTRAP_SEED,
    )


def mae(truth: FloatArray, prediction: FloatArray) -> float:
    valid = np.isfinite(truth) & np.isfinite(prediction)
    return float(np.mean(np.abs(truth[valid] - prediction[valid])))


def execute(
    protocol: dict[str, Any],
    arrays: dict[str, NDArray[Any]],
    invariant: dict[str, NDArray[np.float32]],
    folds: NDArray[np.int64],
    output: Path,
) -> tuple[dict[str, Any], dict[str, FloatArray], list[tuple[str, int, BoostModel]]]:
    truth = np.asarray(arrays["target_ttc"], dtype=np.float64)
    groups = arrays["sequence_id"].astype(str)
    recipe = protocol["estimator"]
    predictions = {
        f"{arm}_{condition}": np.full(len(truth), np.nan, dtype=np.float64)
        for arm in ("clean_control", "mixed_control", "mixed_invariant")
        for condition in ("clean", "eval_jitter")
    }
    fitted: list[tuple[str, int, BoostModel]] = []
    fit_records: list[dict[str, Any]] = []
    for fold in protocol["population"]["folds"]:
        train = np.flatnonzero(folds != int(fold))
        evaluate = np.flatnonzero(folds == int(fold))
        mass = band_mass(truth[train]).astype(np.float64)
        clean_g = np.asarray(arrays["g_clean"][train], dtype=np.float32)
        jitter_g = np.asarray(arrays["g_train_jitter"][train], dtype=np.float32)
        clean_i = invariant["clean"][train]
        jitter_i = invariant["train_jitter"][train]
        target_mixed = np.concatenate((truth[train], truth[train]))
        mass_mixed = 0.5 * np.concatenate((mass, mass))
        designs = {
            "clean_control": (clean_g, truth[train], mass),
            "mixed_control": (np.concatenate((clean_g, jitter_g)), target_mixed, mass_mixed),
            "mixed_invariant": (
                np.concatenate(
                    (
                        np.concatenate((clean_g, clean_i), axis=1),
                        np.concatenate((jitter_g, jitter_i), axis=1),
                    )
                ),
                target_mixed,
                mass_mixed,
            ),
        }
        started = time.time()
        models = {arm: fit_boost(x, y, weight, recipe) for arm, (x, y, weight) in designs.items()}
        fit_records.append(
            {
                "fold": int(fold),
                "train_rows_physical": len(train),
                "eval_rows": len(evaluate),
                "train_sequences": len(set(groups[train])),
                "eval_sequences": sorted(set(groups[evaluate])),
                "fit_seconds_all_arms": time.time() - started,
            }
        )
        for arm, model in models.items():
            fitted.append((arm, int(fold), model))
            for condition in ("clean", "eval_jitter"):
                x = np.asarray(arrays[f"g_{condition}"][evaluate], dtype=np.float32)
                if arm == "mixed_invariant":
                    x = np.concatenate((x, invariant[condition][evaluate]), axis=1)
                predictions[f"{arm}_{condition}"][evaluate] = model.predict_ttc(x)
    if any(not np.isfinite(value).all() for value in predictions.values()):
        raise RuntimeError("OOF predictions are incomplete or non-finite")
    conditions: dict[str, Any] = {}
    for condition in ("clean", "eval_jitter"):
        arms: dict[str, Any] = {}
        for arm in ("clean_control", "mixed_control", "mixed_invariant"):
            prediction = predictions[f"{arm}_{condition}"]
            arms[arm] = {
                "official": summarize(truth, prediction),
                "mae_seconds": mae(truth, prediction),
            }
        candidate = predictions[f"mixed_invariant_{condition}"]
        arms["mixed_invariant"]["minus_clean_control"] = paired_mid(
            truth, candidate, predictions[f"clean_control_{condition}"], groups
        )
        arms["mixed_invariant"]["minus_mixed_control"] = paired_mid(
            truth, candidate, predictions[f"mixed_control_{condition}"], groups
        )
        conditions[condition] = arms
    clean_delta = conditions["clean"]["mixed_invariant"]["minus_clean_control"]
    jitter_delta = conditions["eval_jitter"]["mixed_invariant"]["minus_clean_control"]
    invalid_gates = {
        condition: conditions[condition]["mixed_invariant"]["official"]["invalid_mid"]
        <= conditions[condition]["clean_control"]["official"]["invalid_mid"]
        for condition in ("clean", "eval_jitter")
    }
    gates = {
        "clean_ci95_high_at_most_plus3": clean_delta["ci95_high"] <= 3.0,
        "jitter_ci95_high_at_most_minus10": jitter_delta["ci95_high"] <= -10.0,
        "no_extra_invalids_clean": invalid_gates["clean"],
        "no_extra_invalids_eval_jitter": invalid_gates["eval_jitter"],
    }
    return (
        {
            "schema": "phase_ttc_invariant_box_results_v1",
            "status": "COMPLETE",
            "claim_boundary": protocol["claim_boundary"],
            "population": {
                "rows": len(truth),
                "sequences": len(set(groups)),
                "folds": 5,
                "sealed_rows": 0,
            },
            "feature_fields": list(INVARIANT_FIELDS),
            "conditions": conditions,
            "decision": {"success": bool(all(gates.values())), "gates": gates},
            "fits": fit_records,
        },
        predictions,
        fitted,
    )


def report(result: dict[str, Any]) -> str:
    rows = []
    for condition in ("clean", "eval_jitter"):
        values = result["conditions"][condition]
        for arm in ("clean_control", "mixed_control", "mixed_invariant"):
            summary = values[arm]
            rows.append(
                f"| {condition} | {arm} | {summary['official']['overall_MiD']:.4f} | "
                f"{summary['mae_seconds']:.4f} | {int(summary['official']['invalid_mid'])} |"
            )
    contrast_rows = []
    for condition in ("clean", "eval_jitter"):
        candidate = result["conditions"][condition]["mixed_invariant"]
        for label, key in (
            ("vs clean", "minus_clean_control"),
            ("vs mixed", "minus_mixed_control"),
        ):
            delta = candidate[key]
            contrast_rows.append(
                f"| {condition} | {label} | {delta['point']:.4f} | "
                f"[{delta['ci95_low']:.4f}, {delta['ci95_high']:.4f}] |"
            )
    verdict = "PASA" if result["decision"]["success"] else "NO PASA"
    return "\n".join(
        [
            "# Estimador de caja con señales invariantes · resultado",
            "",
            f"Gate preregistrado: **{verdict}**. Medición exploratoria OOF sobre "
            "dev32; no es holdout.",
            "",
            "| Condición | Brazo | Overall MiD | MAE (s) | Invalids |",
            "|---|---|---:|---:|---:|",
            *rows,
            "",
            "| Condición | Ablation | Δ MiD | IC 95 % por secuencia |",
            "|---|---|---:|---:|",
            *contrast_rows,
            "",
            "Las cajas jitter se reconstruyeron con las semillas publicadas y el recorte "
            "xyxy original. Las señales de centro/aspecto se calcularon después del recorte, "
            "por lo que no se asumió invariancia en bordes.",
            "Las ocho secuencias reservadas no se materializaron ni puntuaron.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", type=Path, default=Path("docs/sota_20261121/invariant_box/PROTOCOL.json")
    )
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument(
        "--partition", type=Path, default=Path("docs/sota_20261121/detector/PARTITION.json")
    )
    parser.add_argument(
        "--outer-protocol",
        type=Path,
        default=Path("docs/sota_20261121/matched_outer/PROTOCOL.json"),
    )
    parser.add_argument(
        "--geometry-cache",
        type=Path,
        default=Path("E:/PHASE_TTC_ROBUST_SCALE_TRAINING/development_geometry.npz"),
    )
    parser.add_argument("--train-data", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/sota_20261121/invariant_box")
    )
    parser.add_argument("--docs", type=Path, default=Path("docs/sota_20261121/invariant_box"))
    args = parser.parse_args()
    os.environ.update({"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"})
    started = time.time()
    protocol = load_protocol(args.protocol, args.protocol_sha256)
    for path, key in (
        (args.train_data, "train_data_sha256"),
        (args.annotations, "annotations_sha256"),
    ):
        if sha256(path) != protocol["source"][key]:
            raise ValueError(f"{key} differs from frozen protocol")
    development, sealed = load_partition(args.partition)
    arrays = load_cache(args.geometry_cache, protocol)
    if set(arrays["sequence_id"].astype(str)) != development:
        raise ValueError("geometry cache is not exactly dev32")
    args.output.mkdir(parents=True, exist_ok=True)
    args.docs.mkdir(parents=True, exist_ok=True)
    feature_path = args.output / "invariant_features.npz"
    invariant = materialize_invariant_features(
        data_path=args.train_data,
        development=development,
        sealed=sealed,
        cache=arrays,
        output=feature_path,
    )
    folds = fold_index(arrays["sequence_id"], args.outer_protocol, development)
    result, predictions, fitted = execute(protocol, arrays, invariant, folds, args.output)
    prediction_path = args.output / "OOF_PREDICTIONS.npz"
    np.savez_compressed(  # pyright: ignore[reportArgumentType]
        prediction_path,
        sample_token=arrays["sample_token"],
        sequence_id=arrays["sequence_id"],
        target_ttc=arrays["target_ttc"],
        fold=folds,
        **predictions,  # pyright: ignore[reportArgumentType]
    )
    import joblib

    models_dir = args.output / "fold_models"
    models_dir.mkdir(exist_ok=True)
    for arm, fold, model in fitted:
        joblib.dump(model.estimator, models_dir / f"{arm}_fold{fold}.joblib")
    if result["decision"]["success"]:
        truth = np.asarray(arrays["target_ttc"], dtype=np.float64)
        mass = band_mass(truth).astype(np.float64)
        mixed_truth = np.concatenate((truth, truth))
        mixed_mass = 0.5 * np.concatenate((mass, mass))
        design = np.concatenate(
            (
                np.concatenate((arrays["g_clean"], invariant["clean"]), axis=1),
                np.concatenate((arrays["g_train_jitter"], invariant["train_jitter"]), axis=1),
            )
        )
        refit = fit_boost(design, mixed_truth, mixed_mass, protocol["estimator"])
        refit_path = args.output / "invariant_box_dev32_refit.joblib"
        joblib.dump(refit.estimator, refit_path)
        result["deployable_refit"] = {
            "created": True,
            "path": str(refit_path),
            "sha256": sha256(refit_path),
        }
    else:
        result["deployable_refit"] = {"created": False, "reason": "preregistered gate did not pass"}
    result.update(
        {
            "protocol_sha256": sha256(args.protocol),
            "partition_sha256": sha256(args.partition),
            "outer_protocol_sha256": sha256(args.outer_protocol),
            "geometry_cache_sha256": sha256(args.geometry_cache),
            "train_data_sha256": sha256(args.train_data),
            "annotations_sha256": sha256(args.annotations),
            "feature_cache_sha256": sha256(feature_path),
            "predictions_sha256": sha256(prediction_path),
            "runtime": {
                "elapsed_seconds": time.time() - started,
                "platform": platform.platform(),
                "cpu_threads": 2,
            },
            "private_test_read": False,
        }
    )
    result_path = args.docs / "RESULTS.json"
    result_path.write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_path = args.docs / "REPORT.md"
    report_path.write_text(report(result), encoding="utf-8")
    receipt = {
        "schema": "phase_ttc_invariant_box_receipt_v1",
        "status": "COMPLETE",
        "decision": result["decision"],
        "protocol_sha256": sha256(args.protocol),
        "results_sha256": sha256(result_path),
        "report_sha256": sha256(report_path),
        "predictions_sha256": sha256(prediction_path),
        "sealed_rows": 0,
    }
    (args.docs / "RUN_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "COMPLETE", "decision": result["decision"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
