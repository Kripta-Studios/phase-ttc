"""Complete the exploratory clean/mixed by 10/19-feature factorial on dev32."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from operational.clean_ttc_boost.run import fit_boost
from operational.invariant_box.run import (
    BOOTSTRAP_SEED,
    fold_index,
    load_cache,
    load_partition,
    load_protocol,
    mae,
    paired_mid,
    sha256,
)
from operational.phase_geometry.metrics import json_safe, summarize
from operational.phase_geometry.weights import band_mass


def paired_mae_ci(
    truth: NDArray[Any],
    candidate: NDArray[Any],
    control: NDArray[Any],
    groups: NDArray[Any],
    *,
    replicates: int = 10_000,
    seed: int = 2026112904,
) -> dict[str, Any]:
    """Cluster bootstrap the row-weighted paired absolute-error difference."""
    delta = np.abs(np.asarray(candidate) - truth) - np.abs(np.asarray(control) - truth)
    names, inverse = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    sums = np.bincount(inverse, weights=delta, minlength=len(names))
    counts = np.bincount(inverse, minlength=len(names)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(replicates, len(names)))
    values = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {
        "point": float(delta.mean()),
        "ci95_low": float(np.quantile(values, 0.025)),
        "ci95_high": float(np.quantile(values, 0.975)),
        "clusters": len(names),
        "replicates": replicates,
        "seed": seed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup-protocol", type=Path, required=True)
    parser.add_argument("--followup-protocol-sha256", required=True)
    parser.add_argument(
        "--primary-protocol",
        type=Path,
        default=Path("docs/sota_20261121/invariant_box/PROTOCOL.json"),
    )
    parser.add_argument(
        "--primary-results",
        type=Path,
        default=Path("docs/sota_20261121/invariant_box/RESULTS.json"),
    )
    parser.add_argument(
        "--primary-predictions",
        type=Path,
        default=Path("artifacts/sota_20261121/invariant_box/OOF_PREDICTIONS.npz"),
    )
    parser.add_argument(
        "--features",
        type=Path,
        default=Path("artifacts/sota_20261121/invariant_box/invariant_features.npz"),
    )
    parser.add_argument(
        "--geometry-cache",
        type=Path,
        default=Path("E:/PHASE_TTC_ROBUST_SCALE_TRAINING/development_geometry.npz"),
    )
    parser.add_argument(
        "--partition",
        type=Path,
        default=Path("docs/sota_20261121/detector/PARTITION.json"),
    )
    parser.add_argument(
        "--outer-protocol",
        type=Path,
        default=Path("docs/sota_20261121/matched_outer/PROTOCOL.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/sota_20261121/invariant_box")
    )
    parser.add_argument("--docs", type=Path, default=Path("docs/sota_20261121/invariant_box"))
    args = parser.parse_args()
    followup = load_protocol(args.followup_protocol, args.followup_protocol_sha256)
    fixed = followup["fixed_inputs"]
    if sha256(args.primary_protocol) != fixed["primary_protocol_sha256"]:
        raise ValueError("primary protocol binding differs")
    if sha256(args.primary_results) != fixed["primary_results_sha256"]:
        raise ValueError("primary results binding differs")
    if sha256(args.features) != fixed["invariant_features_sha256"]:
        raise ValueError("invariant feature binding differs")
    primary_protocol = json.loads(args.primary_protocol.read_text(encoding="utf-8"))
    primary_results = json.loads(args.primary_results.read_text(encoding="utf-8"))
    if primary_results["decision"]["success"]:
        raise ValueError("follow-up expected the frozen primary NO_PASA result")
    arrays = load_cache(args.geometry_cache, primary_protocol)
    with np.load(args.features, allow_pickle=False) as archive:
        invariant = {name: archive[name] for name in ("clean", "eval_jitter")}
    with np.load(args.primary_predictions, allow_pickle=False) as archive:
        primary_predictions = {
            name: archive[name]
            for name in (
                "clean_control_clean",
                "clean_control_eval_jitter",
                "mixed_control_clean",
                "mixed_control_eval_jitter",
                "mixed_invariant_clean",
                "mixed_invariant_eval_jitter",
            )
        }
    development, _ = load_partition(args.partition)
    groups = arrays["sequence_id"].astype(str)
    folds = fold_index(groups, args.outer_protocol, development)
    truth = np.asarray(arrays["target_ttc"], dtype=np.float64)
    predictions = {
        condition: np.full(len(truth), np.nan, dtype=np.float64)
        for condition in ("clean", "eval_jitter")
    }
    import joblib

    model_dir = args.output / "factorial_followup_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(5):
        train = np.flatnonzero(folds != fold)
        evaluate = np.flatnonzero(folds == fold)
        x_train = np.concatenate((arrays["g_clean"][train], invariant["clean"][train]), axis=1)
        model = fit_boost(
            x_train,
            truth[train],
            band_mass(truth[train]),
            primary_protocol["estimator"],
        )
        joblib.dump(model.estimator, model_dir / f"clean_invariant_fold{fold}.joblib")
        for condition in ("clean", "eval_jitter"):
            x_eval = np.concatenate(
                (arrays[f"g_{condition}"][evaluate], invariant[condition][evaluate]), axis=1
            )
            predictions[condition][evaluate] = model.predict_ttc(x_eval)
    if any(not np.isfinite(value).all() for value in predictions.values()):
        raise RuntimeError("follow-up OOF prediction coverage is incomplete")
    conditions: dict[str, Any] = {}
    for condition in ("clean", "eval_jitter"):
        candidate = predictions[condition]
        control = primary_predictions[f"clean_control_{condition}"]
        conditions[condition] = {
            "clean_training_10": {
                "official": summarize(truth, control),
                "mae_seconds": mae(truth, control),
            },
            "clean_training_19": {
                "official": summarize(truth, candidate),
                "mae_seconds": mae(truth, candidate),
            },
            "delta_19_minus_10": {
                "overall_mid": paired_mid(truth, candidate, control, groups),
                "mae_seconds": paired_mae_ci(truth, candidate, control, groups),
            },
        }
    result = {
        "schema": "phase_ttc_invariant_box_factorial_followup_results_v1",
        "status": "COMPLETE",
        "claim_boundary": followup["claim_boundary"],
        "primary_decision_unchanged": primary_results["decision"],
        "conditions": conditions,
        "bootstrap_seed_mid": BOOTSTRAP_SEED,
        "bootstrap_seed_mae": 2026112904,
        "private_test_read": False,
    }
    prediction_path = args.output / "FACTORIAL_FOLLOWUP_OOF.npz"
    np.savez_compressed(
        prediction_path,
        sample_token=arrays["sample_token"],
        sequence_id=groups,
        target_ttc=truth,
        fold=folds,
        clean_training_19_clean=predictions["clean"],
        clean_training_19_eval_jitter=predictions["eval_jitter"],
        **primary_predictions,
    )  # pyright: ignore[reportArgumentType]
    result.update(
        {
            "followup_protocol_sha256": sha256(args.followup_protocol),
            "primary_results_sha256": sha256(args.primary_results),
            "predictions_sha256": sha256(prediction_path),
        }
    )
    result_path = args.docs / "FACTORIAL_RESULTS.json"
    result_path.write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    lines = [
        "# Seguimiento factorial 2×2 · atribución exploratoria",
        "",
        "Este seguimiento no modifica el **NO PASA** del experimento principal.",
        "",
        "| Condición | MiD 10 | MiD 19 | Δ MiD [IC 95 %] | MAE 10 | MAE 19 | Δ MAE [IC 95 %] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in ("clean", "eval_jitter"):
        value = conditions[condition]
        mid = value["delta_19_minus_10"]["overall_mid"]
        mae_delta = value["delta_19_minus_10"]["mae_seconds"]
        lines.append(
            f"| {condition} | {value['clean_training_10']['official']['overall_MiD']:.4f} | "
            f"{value['clean_training_19']['official']['overall_MiD']:.4f} | "
            f"{mid['point']:.4f} [{mid['ci95_low']:.4f}, {mid['ci95_high']:.4f}] | "
            f"{value['clean_training_10']['mae_seconds']:.4f} | "
            f"{value['clean_training_19']['mae_seconds']:.4f} | "
            f"{mae_delta['point']:.4f} [{mae_delta['ci95_low']:.4f}, "
            f"{mae_delta['ci95_high']:.4f}] |"
        )
    report_path = args.docs / "FACTORIAL_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    receipt = {
        "status": "COMPLETE",
        "followup_protocol_sha256": sha256(args.followup_protocol),
        "results_sha256": sha256(result_path),
        "report_sha256": sha256(report_path),
        "predictions_sha256": sha256(prediction_path),
        "primary_decision_modified": False,
    }
    (args.docs / "FACTORIAL_RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "COMPLETE", "conditions": conditions}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
