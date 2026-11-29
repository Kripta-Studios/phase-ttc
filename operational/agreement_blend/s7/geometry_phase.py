"""Run the frozen nested dev32 geometry-phase correction against exact S7."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from operational.agreement_blend.s7.evaluate import (
    _load_scorer,
    _overall_distribution,
    _pooled_distribution,
    _summary,
    sha256,
)
from operational.phase_geometry import geometry, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--s7-predictions", type=Path, required=True)
    parser.add_argument("--geometry-inputs", type=Path, required=True)
    parser.add_argument("--official-scorer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.protocol) != args.protocol_sha256.lower():
        raise ValueError("protocol differs from pre-training freeze")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol["status"] != "FROZEN_BEFORE_TRAINING_AND_SCORING":
        raise ValueError("protocol is not frozen")
    if sha256(args.geometry_inputs) != protocol["inputs"]["sha256"]:
        raise ValueError("geometry input hash differs")
    with np.load(args.s7_predictions, allow_pickle=False) as archive:
        tokens = archive["sample_token"].astype(str)
        groups = archive["sequence_id"].astype(str)
        folds = np.asarray(archive["fold"], dtype=np.int64)
        truth = np.asarray(archive["truth_ttc"], dtype=np.float64)
        control = np.asarray(archive["S7_control"], dtype=np.float64)
    with np.load(args.geometry_inputs, allow_pickle=False) as archive:
        source_tokens = archive["sample_token"].astype(str)
        raw = np.asarray(archive["clean_geometry_raw"], dtype=np.float64)
    index = {token: i for i, token in enumerate(source_tokens.tolist())}
    positions = np.asarray([index[token] for token in tokens], dtype=np.int64)
    x = geometry.learned_inputs(raw[positions])
    if len(tokens) != 69_448 or not np.isfinite(x).all():
        raise ValueError("expected finite geometry on exact dev32")
    target = metrics.ttc_to_phase(truth)
    predicted_phase = np.full(len(tokens), np.nan)
    model_rows = {}
    parameters = protocol["estimator"]
    with threadpool_limits(limits=2):
        for fold in range(5):
            train = folds != fold
            held = folds == fold
            estimator = HistGradientBoostingRegressor(
                loss=parameters["loss"],
                learning_rate=parameters["learning_rate"],
                max_iter=parameters["max_iter"],
                max_leaf_nodes=parameters["max_leaf_nodes"],
                max_depth=parameters["max_depth"],
                min_samples_leaf=parameters["min_samples_leaf"],
                l2_regularization=parameters["l2_regularization"],
                early_stopping=parameters["early_stopping"],
                random_state=parameters["random_state"],
            )
            estimator.fit(x[train], target[train])
            predicted_phase[held] = estimator.predict(x[held])
            model_rows[f"F{fold}"] = {"train": int(train.sum()), "eval": int(held.sum())}
    if not np.isfinite(predicted_phase).all():
        raise ValueError("nested prediction coverage incomplete")
    candidate = metrics.phase_to_ttc(
        0.75 * metrics.ttc_to_phase(control) + 0.25 * predicted_phase
    )
    names = np.unique(groups)
    boot = protocol["bootstrap"]
    draws = np.random.default_rng(boot["seed"]).integers(
        0, len(names), (boot["replicates"], len(names))
    )
    mid_dist = _overall_distribution(truth, candidate, groups, draws) - _overall_distribution(
        truth, control, groups, draws
    )
    mae_rows = np.abs(truth - candidate) - np.abs(truth - control)
    mae_dist = _pooled_distribution(mae_rows, groups, draws)
    mid_ci = np.quantile(mid_dist, [0.025, 0.975])
    mae_ci = np.quantile(mae_dist, [0.025, 0.975])
    control_summary, candidate_summary = _summary(truth, control), _summary(truth, candidate)
    scorer = _load_scorer(args.official_scorer)
    parity = {
        "control": metrics.official_check(scorer, truth, control),
        "candidate": metrics.official_check(scorer, truth, candidate),
    }
    failures = candidate_summary["failures"] == 0 and candidate_summary["invalid_mid"] == 0
    result = {
        "schema": "phase_ttc_dev32_geometry_phase_results_v1",
        "status": "COMPLETE",
        "scope": "strict five-fold dev32 geometry-only proxy; not official benchmark",
        "nesting": {"same_support": True, "models": model_rows, "coverage_exactly_once": True},
        "control": control_summary,
        "candidate": candidate_summary,
        "delta_candidate_minus_S7": {
            "overall_MiD": candidate_summary["overall_MiD"] - control_summary["overall_MiD"],
            "overall_MiD_ci95": mid_ci.tolist(),
            "MAE_seconds": float(mae_rows.mean()),
            "MAE_seconds_ci95": mae_ci.tolist(),
        },
        "gates": {
            "primary_MiD_upper_below_minus_0_5": bool(mid_ci[1] < -0.5),
            "MAE_upper_noninferior": bool(mae_ci[1] <= 0),
            "zero_failures": bool(failures),
            "primary_passed": bool(mid_ci[1] < -0.5 and mae_ci[1] <= 0 and failures),
            "historical_MiD_upper_below_minus_3": bool(mid_ci[1] < -3),
        },
        "official_parity": {
            "differences": parity,
            "maximum": max(parity.values()),
            "scorer_sha256": sha256(args.official_scorer),
        },
        "package_prepared": False,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "PREDICTIONS.npz",
        sample_token=tokens,
        sequence_id=groups,
        fold=folds,
        truth_ttc=truth,
        S7_control=control,
        geometry_phase_oof=predicted_phase,
        candidate=candidate,
    )
    (args.output_dir / "RESULTS.json").write_text(
        json.dumps(metrics.json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {"delta": result["delta_candidate_minus_S7"], "gates": result["gates"]},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
