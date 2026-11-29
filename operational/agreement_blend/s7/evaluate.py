"""Reconstruct S7 head-OOF on dev32 and evaluate the frozen agreement blend."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from operational.agreement_blend.evaluate import agreement_mask, phase_blend
from operational.phase_geometry import metrics

FloatArray = NDArray[np.float64]


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _checked(root: Path, relative: str, expected: str) -> Path:
    path = root / relative
    actual = sha256(path)
    if actual != expected.lower():
        raise ValueError(f"source hash mismatch for {relative}: {actual}")
    return path


def _load_scorer(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("agreement_s7_official_scorer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import official scorer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reconstruct_s7(
    root: Path, protocol: dict[str, Any], tokens: NDArray[np.str_], groups: NDArray[np.str_],
    folds: NDArray[np.int64]
) -> tuple[FloatArray, dict[str, Any]]:
    """Select saved S7 fold predictions by dev32 identity without opening TRAIN40 data fields."""
    identity = protocol["sources"]["train40_identity_only"]
    identity_path = _checked(root, identity["path"], identity["sha256"])
    # np.load is lazy for NPZ members. Deliberately access only the three protocol-allowed
    # identity members; features, widths, geometry and target_ttc are never materialized.
    with np.load(identity_path, allow_pickle=False) as archive:
        if identity["allowed_members"] != ["sample_token", "group_id", "fold"]:
            raise ValueError("identity member allowlist changed")
        source_tokens = archive["sample_token"].astype(str)
        source_groups = archive["group_id"].astype(str)
        source_folds = np.asarray(archive["fold"], dtype=np.int64)
    if len(np.unique(source_tokens)) != len(source_tokens):
        raise ValueError("TRAIN40 identity contains duplicate tokens")
    source_index = {token: row for row, token in enumerate(source_tokens.tolist())}
    try:
        global_rows = np.asarray([source_index[token] for token in tokens], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"dev32 token missing from identity source: {error}") from error
    if not np.array_equal(source_groups[global_rows], groups):
        raise ValueError("dev32 sequence identity differs from TRAIN40 identity")
    if not np.array_equal(source_folds[global_rows], folds):
        raise ValueError("dev32 fold identity differs from TRAIN40 identity")

    row_to_dev = {int(row): index for index, row in enumerate(global_rows)}
    prediction = np.full(len(tokens), np.nan, dtype=np.float64)
    coverage = np.zeros(len(tokens), dtype=np.int64)
    fold_receipts: dict[str, Any] = {}
    for fold in range(5):
        relative, expected_hash = protocol["sources"]["S7_fold_predictions"][f"F{fold}"]
        path = _checked(root, relative, expected_hash)
        with np.load(path, allow_pickle=False) as archive:
            # Only row identity and original TTC prediction are required. Augmented predictions
            # and locations are intentionally not opened.
            rows = np.asarray(archive["rows"], dtype=np.int64)
            values = np.asarray(archive["ttc_orig"], dtype=np.float64)
        selected = 0
        for row, value in zip(rows.tolist(), values.tolist(), strict=True):
            dev_index = row_to_dev.get(row)
            if dev_index is None:
                continue
            if folds[dev_index] != fold:
                raise ValueError("saved S7 fold prediction assigned to a different dev32 fold")
            prediction[dev_index] = value
            coverage[dev_index] += 1
            selected += 1
        fold_receipts[f"F{fold}"] = {
            "sha256": expected_hash,
            "saved_prediction_rows": len(rows),
            "selected_dev32_rows": selected,
        }
    if not np.all(coverage == 1) or not np.isfinite(prediction).all():
        raise ValueError("S7 dev32 coverage is not exactly once and finite")
    return prediction, {
        "identity_members_materialized": identity["allowed_members"],
        "feature_members_materialized": 0,
        "label_members_materialized": 0,
        "reserved_sequence_features_or_labels_materialized": 0,
        "coverage_min": int(coverage.min()),
        "coverage_max": int(coverage.max()),
        "folds": fold_receipts,
    }


def _cluster_stats(values: FloatArray, groups: NDArray[np.str_]) -> tuple[FloatArray, FloatArray]:
    names, inverse = np.unique(groups.astype(str), return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(names)).astype(np.float64)
    counts = np.bincount(inverse, minlength=len(names)).astype(np.float64)
    return sums, counts


def _pooled_distribution(
    values: FloatArray, groups: NDArray[np.str_], draws: NDArray[np.int64]
) -> FloatArray:
    sums, counts = _cluster_stats(values, groups)
    return sums[draws].sum(1) / counts[draws].sum(1)


def _overall_distribution(
    truth: FloatArray, prediction: FloatArray, groups: NDArray[np.str_], draws: NDArray[np.int64]
) -> FloatArray:
    sums, counts, _ = metrics.cluster_sums(
        metrics.row_mid(truth, prediction), metrics.band_index(truth), groups
    )
    return (sums[draws].sum(1) / counts[draws].sum(1)) @ metrics.WEIGHT_VECTOR


def _summary(truth: FloatArray, prediction: FloatArray) -> dict[str, Any]:
    return {
        **metrics.summarize(truth, prediction),
        "mae": float(np.mean(np.abs(truth - prediction))),
        "failures": int(metrics.failed(prediction).sum()),
    }


def _bands(
    truth: FloatArray, control: FloatArray, candidate: FloatArray, unfiltered: FloatArray,
    activated: NDArray[np.bool_], groups: NDArray[np.str_], draws: NDArray[np.int64]
) -> dict[str, Any]:
    band_ids = metrics.band_index(truth)
    control_mid = metrics.row_mid(truth, control)
    candidate_mid = metrics.row_mid(truth, candidate)
    raw_mid = metrics.row_mid(truth, unfiltered)
    output: dict[str, Any] = {}
    group_names = np.unique(groups.astype(str))
    for index, name in enumerate(metrics.BANDS):
        member = band_ids == index
        # Preserve the common 32-sequence draw indices by aggregating zeros/counts over the
        # full group universe, rather than regenerating a band-specific group index.
        delta_mid = np.where(member, candidate_mid - control_mid, 0.0)
        delta_mae = np.where(
            member, np.abs(truth - candidate) - np.abs(truth - control), 0.0
        )
        inverse = np.searchsorted(group_names, groups.astype(str))
        counts = np.bincount(inverse, weights=member.astype(float), minlength=len(group_names))
        mid_sums = np.bincount(inverse, weights=delta_mid, minlength=len(group_names))
        mae_sums = np.bincount(inverse, weights=delta_mae, minlength=len(group_names))
        denom = counts[draws].sum(1)
        mid_dist = mid_sums[draws].sum(1) / denom
        mae_dist = mae_sums[draws].sum(1) / denom
        output[name] = {
            "rows": int(member.sum()),
            "activated_queries": int((member & activated).sum()),
            "activation_rate": float(activated[member].mean()),
            "MiD": {
                "S7_control": float(control_mid[member].mean()),
                "agreement_candidate": float(candidate_mid[member].mean()),
                "unfiltered_descriptive": float(raw_mid[member].mean()),
                "delta": float((candidate_mid[member] - control_mid[member]).mean()),
                "paired_ci95": np.quantile(mid_dist, [0.025, 0.975]).tolist(),
            },
            "MAE_seconds": {
                "S7_control": float(np.abs(truth[member] - control[member]).mean()),
                "agreement_candidate": float(np.abs(truth[member] - candidate[member]).mean()),
                "unfiltered_descriptive": float(np.abs(truth[member] - unfiltered[member]).mean()),
                "delta": float(delta_mae[member].mean()),
                "paired_ci95": np.quantile(mae_dist, [0.025, 0.975]).tolist(),
            },
        }
    return output


def execute(
    root: Path, protocol: dict[str, Any], scorer_path: Path
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Execute the frozen S7 comparison once, without tuning."""
    source = protocol["sources"]["dev32_aligned"]
    aligned_path = _checked(root, source["path"], source["sha256"])
    with np.load(aligned_path, allow_pickle=False) as archive:
        tokens = archive["sample_token"].astype(str)
        groups = archive["sequence_id"].astype(str)
        folds = np.asarray(archive["fold"], dtype=np.int64)
        truth = np.asarray(archive["truth_ttc"], dtype=np.float64)
        boost = np.asarray(archive["clean_boost"], dtype=np.float64)
    if len(tokens) != 69_448 or len(np.unique(groups)) != 32:
        raise ValueError("aligned source is not the frozen dev32 population")
    control, reconstruction = reconstruct_s7(root, protocol, tokens, groups, folds)
    activated = agreement_mask(control, boost, 2.0)
    unfiltered = phase_blend(control, boost)
    candidate = np.where(activated, unfiltered, control)
    names = np.unique(groups.astype(str))
    boot = protocol["bootstrap"]
    draws = np.random.default_rng(int(boot["seed"])).integers(
        0, len(names), (int(boot["replicates"]), len(names))
    )
    control_dist = _overall_distribution(truth, control, groups, draws)
    candidate_dist = _overall_distribution(truth, candidate, groups, draws)
    mid_dist = candidate_dist - control_dist
    mae_delta = np.abs(truth - candidate) - np.abs(truth - control)
    mae_dist = _pooled_distribution(mae_delta, groups, draws)
    mid_ci = np.quantile(mid_dist, [0.025, 0.975])
    mae_ci = np.quantile(mae_dist, [0.025, 0.975])
    summaries = {name: _summary(truth, values) for name, values in {
        "S7_control": control, "agreement_candidate": candidate,
        "unfiltered_blend_descriptive": unfiltered,
    }.items()}
    scorer = _load_scorer(scorer_path)
    parity = {
        name: metrics.official_check(scorer, truth, values)
        for name, values in {
            "S7_control": control, "agreement_candidate": candidate,
            "unfiltered_blend_descriptive": unfiltered,
        }.items()
    }
    parity_max = max(parity.values())
    if parity_max > 1e-12:
        raise ValueError(f"official scorer parity differs by {parity_max}")
    exact_coverage = len(control) == len(candidate) == len(boost) == 69_448
    zero_failures = all(
        s["failures"] == 0 and s["invalid_mid"] == 0
        for s in (summaries["S7_control"], summaries["agreement_candidate"])
    )
    passed = bool(exact_coverage and zero_failures and mid_ci[1] < 0 and mae_ci[1] < 0)
    point_mid = float(
        summaries["agreement_candidate"]["overall_MiD"]
        - summaries["S7_control"]["overall_MiD"]
    )
    hurdle = float(protocol["decision"]["official_improvement_target_MiD"])
    robust_hurdle = bool(-mid_ci[1] > hurdle)
    result = {
        "schema": "phase_ttc_agreement_blend_s7_results_v1",
        "status": "COMPLETE",
        "scope": "dev32_head_OOF_proxy_only_not_official_benchmark",
        "population": {
            "rows": len(tokens),
            "sequences": len(names),
            "folds": sorted(set(folds.tolist())),
        },
        "reconstruction": reconstruction,
        "activation": {
            "queries": int(activated.sum()), "rate": float(activated.mean()),
            "fallback_to_S7_queries": int((~activated).sum()),
        },
        "scores": summaries,
        "primary_paired_delta_candidate_minus_S7": {
            "overall_MiD": point_mid, "overall_MiD_ci95": mid_ci.tolist(),
            "MAE_seconds": float(mae_delta.mean()), "MAE_seconds_ci95": mae_ci.tolist(),
        },
        "errors_by_official_band": _bands(
            truth, control, candidate, unfiltered, activated, groups, draws
        ),
        "official_parity": {
            "status": "PASS", "checks": len(parity), "absolute_differences": parity,
            "maximum_absolute_difference": parity_max, "tolerance": 1e-12,
            "scorer_sha256": sha256(scorer_path),
        },
        "gates": {
            "exact_coverage": exact_coverage, "zero_failures_and_invalid_mid": zero_failures,
            "MiD_ci95_upper_below_zero": bool(mid_ci[1] < 0),
            "MAE_ci95_upper_below_zero": bool(mae_ci[1] < 0), "passed": passed,
        },
        "official_below_23_hurdle": {
            "public_anchor": 23.47, "required_improvement": hurdle,
            "dev32_point_improvement_exceeds_hurdle": bool(-point_mid > hurdle),
            "dev32_robust_improvement_exceeds_hurdle": robust_hurdle,
            "authorized_inference": (
                "none; dev32 head-OOF cannot establish an official score below 23"
            ),
        },
        "candidate_package": {
            "prepared": False, "reason": "This measurement prohibits Test12 access and packaging."
        },
    }
    arrays: dict[str, NDArray[Any]] = {
        "sample_token": tokens, "sequence_id": groups, "fold": folds, "truth_ttc": truth,
        "S7_control": control, "clean_boost": boost, "agreement_activated": activated,
        "agreement_candidate": candidate, "unfiltered_blend_descriptive": unfiltered,
    }
    return result, arrays


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--official-scorer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.protocol) != args.protocol_sha256.lower():
        raise ValueError("protocol hash differs from the pre-scoring freeze")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if protocol["status"] != "FROZEN_BEFORE_SCORING":
        raise ValueError("protocol is not frozen")
    result, arrays = execute(args.root.resolve(), protocol, args.official_scorer)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions = args.output_dir / "PREDICTIONS.npz"
    np.savez_compressed(predictions, **arrays)
    result["hashes"] = {
        "protocol": sha256(args.protocol), "predictions": sha256(predictions),
    }
    results = args.output_dir / "RESULTS.json"
    results.write_text(
        json.dumps(metrics.json_safe(result), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "delta": result["primary_paired_delta_candidate_minus_S7"],
                "gates": result["gates"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
