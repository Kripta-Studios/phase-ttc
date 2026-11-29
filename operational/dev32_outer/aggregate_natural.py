"""Aggregate strict natural-V folds, bootstrap routes, and audit heterogeneity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from operational.phase_geometry.metrics import (
    BAND_WEIGHTS,
    BANDS,
    band_index,
    bootstrap_overall,
    json_safe,
    row_mid,
    summarize,
)

from .dev32_history import _sha256


def _deltas(truth: np.ndarray, control: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    mid = summarize(truth, candidate)["overall_MiD"] - summarize(truth, control)["overall_MiD"]
    mae = np.mean(np.abs(candidate - truth)) - np.mean(np.abs(control - truth))
    return float(mid), float(mae)


def _weighted_deltas(
    truth: np.ndarray, control: np.ndarray, candidate: np.ndarray, weights: np.ndarray
) -> tuple[float, float]:
    bands = band_index(truth)
    paired = row_mid(truth, candidate) - row_mid(truth, control)
    overall = 0.0
    for index, name in enumerate(BANDS):
        member = (bands == index) & np.isfinite(paired) & (weights > 0)
        if not member.any():
            return float("nan"), float("nan")
        overall += BAND_WEIGHTS[name] * float(np.average(paired[member], weights=weights[member]))
    mae = np.abs(candidate - truth) - np.abs(control - truth)
    return float(overall), float(np.average(mae, weights=weights))


def _weighted_sequence_bootstrap(
    truth: np.ndarray,
    control: np.ndarray,
    candidate: np.ndarray,
    weights: np.ndarray,
    sequence: np.ndarray,
) -> dict[str, object]:
    unique = np.unique(sequence)
    rng = np.random.default_rng(20261129)
    draws = np.empty((10_000, 2), np.float64)
    for draw in range(len(draws)):
        sampled = rng.choice(unique, len(unique), replace=True)
        ids = np.concatenate([np.flatnonzero(sequence == name) for name in sampled])
        draws[draw] = _weighted_deltas(truth[ids], control[ids], candidate[ids], weights[ids])
    return {
        "overall_MiD": np.nanquantile(draws[:, 0], [0.025, 0.975]).tolist(),
        "mae_s": np.nanquantile(draws[:, 1], [0.025, 0.975]).tolist(),
        "undefined_MiD_draws": int((~np.isfinite(draws[:, 0])).sum()),
        "undefined_mae_draws": int((~np.isfinite(draws[:, 1])).sum()),
        "draws": len(draws),
        "seed": 20261129,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=Path, action="append", required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--census", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    lineage = json.loads(args.lineage.read_text(encoding="utf-8"))
    if lineage["aggregator_sha256"] != _sha256(Path(__file__)):
        raise ValueError("aggregator differs from pre-score sealed lineage")
    if lineage["panel_sha256"] != _sha256(args.panel):
        raise ValueError("panel differs from pre-score sealed lineage")
    if lineage["protocol_sha256"] != _sha256(args.protocol):
        raise ValueError("protocol differs from pre-score sealed lineage")
    if lineage["label_free_census_sha256"] != _sha256(args.census):
        raise ValueError("census differs from pre-score sealed lineage")
    if len(args.fold) != 5:
        raise ValueError("exactly five natural folds required")
    panel = json.loads(args.panel.read_text(encoding="utf-8"))["folds"]
    parts: list[dict[str, np.ndarray]] = []
    fold_ids: list[np.ndarray] = []
    receipts: list[dict[str, object]] = []
    for root in args.fold:
        receipt = json.loads((root / "RESULTS.json").read_text(encoding="utf-8"))
        fold_id = int(receipt["fold"])
        if not all(
            (
                receipt["status"] == "COMPLETE",
                receipt["parquet_pushdown"] is True,
                receipt["v_targets_loaded_after_prediction"] is True,
                receipt["boost_fit_roles"] == ["P", "H"],
                receipt["panel_sha256_before"] == _sha256(args.panel),
            )
        ):
            raise ValueError("fold is not a clean natural endpoint")
        checkpoint, blind, scored = (
            root / "CHECKPOINT.pt",
            root / "BLIND_PREDICTIONS.npz",
            root / "SCORED_PREDICTIONS.npz",
        )
        if any(
            (
                _sha256(checkpoint) != receipt["checkpoint_sha256"],
                _sha256(blind) != receipt["blind_predictions_sha256"],
                _sha256(scored) != receipt["predictions_sha256"],
            )
        ):
            raise ValueError("checkpoint or prediction hash changed")
        with np.load(scored, allow_pickle=False) as archive:
            part = {name: archive[name] for name in archive.files}
        with np.load(blind, allow_pickle=False) as archive:
            for name in ("sample_token", "control", "boost", "activated", "agreement"):
                if not np.array_equal(part[name], archive[name]):
                    raise ValueError(f"scored output differs from blind output: {name}")
        if part["sample_token"].astype(str).tolist() != panel[str(fold_id)]["V"]["tokens"]:
            raise ValueError("V identities differ from the frozen natural panel")
        parts.append(part)
        fold_ids.append(np.full(len(part["sample_token"]), fold_id, np.int8))
        receipts.append(receipt)
    if {int(value) for ids in fold_ids for value in np.unique(ids)} != set(range(5)):
        raise ValueError("fold coverage differs")
    values = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}
    folds = np.concatenate(fold_ids)
    tokens = values["sample_token"].astype(str)
    sequence = np.asarray([token.split("_")[0] for token in tokens])
    if len(tokens) != 1280 or len(set(tokens)) != 1280 or len(np.unique(sequence)) != 32:
        raise ValueError("natural OOF population must contain 1,280 unique rows / 32 routes")
    truth = values["truth_ttc"].astype(np.float64)
    control = values["control"].astype(np.float64)
    agreement = values["agreement"].astype(np.float64)
    pooled_mid, pooled_mae = _deltas(truth, control, agreement)
    unique = np.unique(sequence)
    paired_mid = row_mid(truth, agreement) - row_mid(truth, control)
    paired_mae = np.abs(agreement - truth) - np.abs(control - truth)
    mid_bootstrap = bootstrap_overall(
        paired_mid, band_index(truth), sequence, replicates=10_000, seed=20261129
    )
    rng = np.random.default_rng(20261129)
    bootstrap = np.empty((10_000, 2), np.float64)
    for draw in range(len(bootstrap)):
        sampled = rng.choice(unique, len(unique), replace=True)
        ids = np.concatenate([np.flatnonzero(sequence == name) for name in sampled])
        bootstrap[draw, 0] = np.nan
        bootstrap[draw, 1] = float(np.mean(paired_mae[ids]))
    # Persist the robust cluster implementation's MiD summary; only MAE needs raw draws here.
    intervals = np.asarray(
        [
            [mid_bootstrap["ci95_low"], np.nanquantile(bootstrap[:, 1], 0.025)],
            [mid_bootstrap["ci95_high"], np.nanquantile(bootstrap[:, 1], 0.975)],
        ]
    )
    per_sequence: dict[str, object] = {}
    loo: dict[str, object] = {}
    sequence_mid: list[float] = []
    sequence_mae: list[float] = []
    all_ids = np.arange(len(tokens))
    for name in unique:
        ids = np.flatnonzero(sequence == name)
        mean_row_mid = float(np.nanmean(paired_mid[ids]))
        mae = float(np.mean(paired_mae[ids]))
        sequence_mid.append(mean_row_mid)
        sequence_mae.append(mae)
        per_sequence[str(name)] = {
            "rows": len(ids),
            "mean_row_mid_delta": mean_row_mid,
            "mae_delta": mae,
            "band_support": {
                band: int((band_index(truth[ids]) == index).sum())
                for index, band in enumerate(BANDS)
            },
        }
        kept = all_ids[sequence != name]
        loo_mid, loo_mae = _deltas(truth[kept], control[kept], agreement[kept])
        loo[str(name)] = {
            "mid_delta_without_sequence": loo_mid,
            "mae_delta_without_sequence": loo_mae,
            "mid_pooled_contribution": loo_mid - pooled_mid,
            "mae_pooled_contribution": loo_mae - pooled_mae,
        }
    per_fold: dict[str, object] = {}
    for fold_id in range(5):
        ids = np.flatnonzero(folds == fold_id)
        mid, mae = _deltas(truth[ids], control[ids], agreement[ids])
        per_fold[str(fold_id)] = {"rows": len(ids), "mid_delta": mid, "mae_delta": mae}
    failed = int((~np.isfinite(truth) | ~np.isfinite(control) | ~np.isfinite(agreement)).sum())
    invalid_control = float(summarize(truth, control)["invalid_mid"])
    invalid_agreement = float(summarize(truth, agreement)["invalid_mid"])
    census = json.loads(args.census.read_text(encoding="utf-8"))
    census_counts = census["sequence_counts"]
    sample_counts = {name: int((sequence == name).sum()) for name in unique}
    census_weights = np.asarray(
        [census_counts[str(name)] / sample_counts[str(name)] for name in sequence], np.float64
    )
    t_count = np.asarray(
        [census["sampled_producer_frame_count"][str(token)] for token in tokens], np.int8
    )
    census_delta = _weighted_deltas(truth, control, agreement, census_weights)
    census_bootstrap = _weighted_sequence_bootstrap(
        truth, control, agreement, census_weights, sequence
    )
    t2 = t_count == 2
    t3 = t_count == 3
    t_calibration_supported = bool(
        all(t2[folds == fold_id].any() and t3[folds == fold_id].any() for fold_id in range(5))
    )
    calibrated_weights = census_weights.copy()
    if t_calibration_supported:
        target_t2 = float(census["t2_fraction"])
        calibrated_weights[t2] *= target_t2 / census_weights[t2].sum()
        calibrated_weights[t3] *= (1.0 - target_t2) / census_weights[t3].sum()
        calibrated_delta = _weighted_deltas(truth, control, agreement, calibrated_weights)
        calibrated_bootstrap = _weighted_sequence_bootstrap(
            truth, control, agreement, calibrated_weights, sequence
        )
    else:
        calibrated_delta = (float("nan"), float("nan"))
        calibrated_bootstrap = None
    gates = {
        "mid_bootstrap95_upper_below_minus_0_5": bool(intervals[1, 0] < -0.5),
        "mae_bootstrap95_upper_nonpositive": bool(intervals[1, 1] <= 0),
        "exact_coverage": bool(len(tokens) == 1280),
        "zero_excess_failures_or_invalid_mid": bool(
            failed == 0 and invalid_agreement <= invalid_control
        ),
    }
    gates["joint_pass"] = all(gates.values())
    result = {
        "schema": "phase_ttc_dev32_natural_concordance_fivefold_summary_v1",
        "status": "COMPLETE_GATE_PASS" if gates["joint_pass"] else "COMPLETE_GATE_FAIL",
        "rows": len(tokens),
        "sequences": len(unique),
        "folds": 5,
        "panel_sha256": _sha256(args.panel),
        "protocol_sha256": _sha256(args.protocol),
        "natural_distribution": {
            "t2_rows": int(sum(panel[str(i)]["V"]["t2"] for i in range(5))),
            "t3_rows": int(sum(panel[str(i)]["V"]["t3"] for i in range(5))),
            "history_length_counts": {
                str(length): int(
                    sum(
                        panel[str(i)]["V"]["history_length_counts"].get(str(length), 0)
                        for i in range(5)
                    )
                )
                for length in range(1, 6)
            },
        },
        "control": summarize(truth, control),
        "agreement": summarize(truth, agreement),
        "paired_delta_agreement_minus_control": {"overall_MiD": pooled_mid, "mae_s": pooled_mae},
        "sequence_bootstrap95": {
            "overall_MiD": intervals[:, 0].tolist(),
            "mae_s": intervals[:, 1].tolist(),
            "draws": len(bootstrap),
            "seed": 20261129,
            "undefined_mid_replicates": mid_bootstrap["undefined_replicates"],
        },
        "query_census_standardized": {
            "census_sha256": _sha256(args.census),
            "overall_MiD_delta": census_delta[0],
            "mae_s_delta": census_delta[1],
            "sequence_bootstrap95": census_bootstrap,
            "scope": "descriptive N_seq/n_seq standardization; not exact 69,448-row inference",
        },
        "query_census_t2_t3_calibrated": {
            "supported": t_calibration_supported,
            "target_t2_fraction": float(census["t2_fraction"]),
            "overall_MiD_delta": calibrated_delta[0],
            "mae_s_delta": calibrated_delta[1],
            "sequence_bootstrap95": calibrated_bootstrap,
        },
        "per_fold": per_fold,
        "per_sequence": per_sequence,
        "heterogeneity": {
            "sequence_mean_row_mid_delta_sd": float(np.std(sequence_mid, ddof=1)),
            "sequence_mean_row_mid_delta_range": [
                float(np.min(sequence_mid)),
                float(np.max(sequence_mid)),
            ],
            "sequences_improving_mean_row_mid": int(np.sum(np.asarray(sequence_mid) < 0)),
            "sequence_mae_delta_sd": float(np.std(sequence_mae, ddof=1)),
            "sequence_mae_delta_range": [float(np.min(sequence_mae)), float(np.max(sequence_mae))],
            "sequences_improving_mae": int(np.sum(np.asarray(sequence_mae) < 0)),
        },
        "leave_one_sequence_out": loo,
        "activation_rows": int(values["activated"].sum()),
        "failed_rows": failed,
        "invalid_mid_control": invalid_control,
        "invalid_mid_agreement": invalid_agreement,
        "gates": gates,
        "fold_seconds": [receipt["seconds"] for receipt in receipts],
        "checkpoint_sha256": {
            str(receipt["fold"]): receipt["checkpoint_sha256"] for receipt in receipts
        },
        "claim_boundary": (
            "natural-distribution reduced dev32 OOF panel; no reserve sequences or Test12"
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    merged = args.output_dir / "OOF_PREDICTIONS.npz"
    np.savez_compressed(merged, fold_id=folds, **values)
    np.savez_compressed(args.output_dir / "SEQUENCE_BOOTSTRAP.npz", mae_delta=bootstrap[:, 1])
    result["predictions_sha256"] = _sha256(merged)
    result["bootstrap_sha256"] = _sha256(args.output_dir / "SEQUENCE_BOOTSTRAP.npz")
    (args.output_dir / "SUMMARY.json").write_text(
        json.dumps(json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(json_safe(result), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
