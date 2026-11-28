"""Evaluate the preregistered WP2 candidate without opening private-test inputs.

The command consumes only frozen TRAIN40 head-fold artifacts.  It never trains,
packages, uploads, or reads Test12/FCWD data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np
from numpy.typing import NDArray

from operational.geometry_robust import robust
from operational.phase_geometry import geometry
from operational.phase_geometry.metrics import (
    BANDS,
    WEIGHT_VECTOR,
    band_index,
    failed,
    json_safe,
    row_mid,
    summarize,
)

SEEDS = (7, 13, 21)
FOLDS = (0, 1, 2, 3, 4)
BOOTSTRAP_SEED = 20261128
BOOTSTRAP_REPLICATES = 10_000
HEAD_FOLD_THRESHOLD = -3.0
TEST_ANCHOR = 23.47
WP3_PROTOCOL_SHA256 = "048248561efddb2cdf64ae46585c50dcde4edf1cd3e6eb05208010ae7421ccbe"
WP3_RESULTS_SHA256 = "f3cc6acbf0f52c2c155285573fea5443f1fa49094cc409575da51891b6ba352a"
WP3_MANIFEST_SHA256 = "40efb58ab970ab410399b1a3e30b190dbb9eef2ff4032eff3d32cf661c52ca1b"
WP3_PREDICTIONS_SHA256 = "d27368497241a3702c47a4b4b362a788c26a4d91b7172ca8966cba9f1fd1c94f"


def _npz(path: Path) -> dict[str, NDArray[Any]]:
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def stitch_jobs(
    jobs: Path,
    arm: str,
    seeds: tuple[int, ...],
    expected_fold: NDArray[Any],
) -> dict[str, NDArray[np.float64]]:
    """Stitch frozen fold files, rejecting overlap, leakage, and missing rows."""
    folds = np.asarray(expected_fold, dtype=np.int64)
    rows = len(folds)
    orig = np.full((len(seeds), rows), np.nan, dtype=np.float64)
    aug = np.full_like(orig, np.nan)
    coverage = np.zeros((len(seeds), rows), dtype=np.int8)
    for seed_index, seed in enumerate(seeds):
        for fold in FOLDS if set(np.unique(folds)) == set(FOLDS) else tuple(np.unique(folds)):
            path = jobs / f"{arm}__F{fold}__S{seed}.npz"
            part = _npz(path)
            held_out = np.asarray(part["rows"], dtype=np.int64)
            if len(np.unique(held_out)) != len(held_out):
                raise ValueError(f"{path.name}: duplicate rows")
            if (held_out < 0).any() or (held_out >= rows).any():
                raise ValueError(f"{path.name}: row outside population")
            if not np.all(folds[held_out] == fold):
                raise ValueError(f"{path.name}: row does not belong to fold {fold}")
            if np.any(coverage[seed_index, held_out]):
                raise ValueError(f"{path.name}: duplicate OOF coverage")
            if len(part["ttc_orig"]) != len(held_out) or len(part["ttc_aug"]) != len(held_out):
                raise ValueError(f"{path.name}: prediction length mismatch")
            orig[seed_index, held_out] = part["ttc_orig"]
            aug[seed_index, held_out] = part["ttc_aug"]
            coverage[seed_index, held_out] += 1
    if not np.all(coverage == 1):
        raise ValueError(f"{arm}: coverage is not exactly one prediction per row and seed")
    if not (np.isfinite(orig).all() and np.isfinite(aug).all()):
        raise ValueError(f"{arm}: non-finite prediction")
    return {"orig": orig, "aug": aug}


def seed_policy_from_wp3(results: dict[str, Any]) -> str:
    """Apply only the fully identified, preregistered WP3 decision."""
    expected = {
        "schema": "wp3_seed_average_results_v2",
        "protocol_sha256": WP3_PROTOCOL_SHA256,
        "arm": "RGB_ROBUST_CS",
        "seeds": list(SEEDS),
    }
    for field, value in expected.items():
        if results.get(field) != value:
            raise ValueError(f"WP3 {field} is not the preregistered authority")
    bootstrap = results.get("bootstrap")
    if bootstrap != {"replicates": 10_000, "seed": 20261128, "unit": "whole_sequence"}:
        raise ValueError("WP3 bootstrap contract does not match the preregistration")
    decision = results.get("decision")
    if not isinstance(decision, dict):
        raise ValueError("WP3 decision is missing")
    for field, value in {
        "population": "NOSAT",
        "candidate": "MEAN_S7_S13_S21",
        "comparator": "S7",
    }.items():
        if decision.get(field) != value:
            raise ValueError(f"WP3 decision {field} is not preregistered")
    if not isinstance(decision.get("passes"), bool):
        raise ValueError("WP3 decision passes must be boolean")
    artifact = results.get("artifact")
    required_columns = {
        "row_index",
        "sample_token",
        "sequence_id",
        "fold",
        "SINGLE_S7_ttc",
        "MEAN_S7_S13_S21_ttc",
    }
    if (
        not isinstance(artifact, dict)
        or artifact.get("sha256") != WP3_PREDICTIONS_SHA256
        or artifact.get("rows") != 88_744
        or not required_columns.issubset(set(artifact.get("columns", [])))
    ):
        raise ValueError("WP3 prediction artifact contract is incomplete or unbound")
    return "MEAN_S7_S13_S21" if decision["passes"] else "SINGLE_S7"


def validate_wp3_evidence(
    results: dict[str, Any],
    *,
    results_path: Path,
    manifest_path: Path,
    predictions_path: Path,
) -> dict[str, Any]:
    """Bind the semantic WP3 verdict to the definitive tracked bytes."""
    policy = seed_policy_from_wp3(results)
    actual = {
        "results_sha256": sha256(results_path),
        "manifest_sha256": sha256(manifest_path),
        "predictions_sha256": sha256(predictions_path),
    }
    expected = {
        "results_sha256": WP3_RESULTS_SHA256,
        "manifest_sha256": WP3_MANIFEST_SHA256,
        "predictions_sha256": WP3_PREDICTIONS_SHA256,
    }
    if actual != expected:
        raise ValueError("WP3 definitive evidence SHA-256 mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema") != "wp3_seed_average_artifact_v2"
        or manifest.get("protocol_sha256") != WP3_PROTOCOL_SHA256
        or manifest.get("artifact", {}).get("sha256") != actual["predictions_sha256"]
        or manifest.get("artifact", {}).get("rows") != 88_744
    ):
        raise ValueError("WP3 manifest does not bind the preregistered artifact")
    return {"policy": policy, **actual, "validated": True}


def _hash_by_suffix(records: dict[str, Any], suffix: str) -> str:
    matches = [
        str(value) for key, value in records.items() if str(key).replace("\\", "/").endswith(suffix)
    ]
    if len(matches) != 1:
        raise ValueError(f"receipt does not identify exactly one {suffix}")
    return matches[0]


def validate_gate_evidence(
    gate_meta: dict[str, Any],
    no_future: dict[str, Any],
    *,
    root: Path,
    gate_results: Path,
    gate_predictions: Path,
    gate_no_future: Path,
    gate_manifest: Path,
    gate_work: Path,
    train_inputs: Path,
    robust_work: Path,
    content_work: Path,
) -> dict[str, Any]:
    """Verify the inherited head-only gate, its inputs and its tracked receipts."""
    checks = {
        "schema": gate_meta.get("schema") == "p5_reliability_gate_results_v1",
        "head_only_oof": gate_meta.get("head_only_oof") is True,
        "not_full_system_oof": gate_meta.get("full_system_oof") is False,
        "seeds": gate_meta.get("seeds") == list(SEEDS),
        "no_future_schema": no_future.get("schema") == "p5_reliability_no_future_v1",
        "no_future_passes": no_future.get("passes") is True,
    }
    actual_inputs = {
        "train_inputs.npz": sha256(train_inputs),
        "robust_work.npz": sha256(robust_work),
        "content_work.npz": sha256(content_work),
    }
    recorded_inputs = gate_meta.get("inputs")
    if not isinstance(recorded_inputs, dict):
        raise ValueError("gate input receipt is missing")
    checks["input_hashes"] = all(
        _hash_by_suffix(recorded_inputs, suffix) == digest
        for suffix, digest in actual_inputs.items()
    )
    prediction_hash = sha256(gate_predictions)
    checks["prediction_hash"] = (
        gate_meta.get("outputs", {}).get("predictions_sha256") == prediction_hash
    )
    protocol_path = root / "operational/reliability_gate/PROTOCOL.md"
    checks["protocol_hash"] = gate_meta.get("protocol_sha256") == sha256(protocol_path)

    no_future_inputs = no_future.get("inputs")
    if not isinstance(no_future_inputs, dict):
        raise ValueError("gate causal receipt inputs are missing")
    checks["causal_input_hashes"] = all(
        _hash_by_suffix(no_future_inputs, suffix) == digest
        for suffix, digest in actual_inputs.items()
    )
    causal_sources = no_future.get("causal_source_sha256")
    if not isinstance(causal_sources, dict):
        raise ValueError("gate causal source receipt is missing")
    checks["causal_source_hashes"] = all(
        sha256(root / Path(name.replace("\\", "/"))) == digest
        for name, digest in causal_sources.items()
    )

    manifest = json.loads(gate_manifest.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    checks["manifest_schema"] = manifest.get("schema") == "p5_reliability_manifest_v1"
    checks["manifest_predictions"] = (
        files.get("PREDICTIONS.npz", {}).get("sha256") == prediction_hash
    )
    checks["manifest_results"] = files.get("RESULTS.json", {}).get("sha256") == sha256(gate_results)
    checks["manifest_no_future"] = files.get("NO_FUTURE.json", {}).get("sha256") == sha256(
        gate_no_future
    )
    fold_hashes: dict[str, dict[str, str]] = {}
    fold_receipts_semantic = True
    fold_bytes_match_declared = True
    for fold in FOLDS:
        name = f"F{fold}"
        expected_fold = gate_meta.get("executed_fold_artifacts", {}).get(name, {})
        paths = {
            "predictions_sha256": gate_work / f"{name}.npz",
            "receipt_sha256": gate_work / f"{name}.json",
        }
        actual_fold = {key: sha256(path) for key, path in paths.items()}
        fold_hashes[name] = {
            **actual_fold,
            "weights_sha256_declared_not_reopened": str(expected_fold.get("weights_sha256", "")),
        }
        if any(actual_fold[key] != expected_fold.get(key) for key in actual_fold):
            fold_bytes_match_declared = False
        receipt = json.loads(paths["receipt_sha256"].read_text(encoding="utf-8"))
        jobs = receipt.get("jobs", [])
        expected_jobs = {
            (arm, seed) for arm in ("RELIABILITY_CONTENT", "RELIABILITY_NULL") for seed in SEEDS
        }
        observed_jobs = {(job.get("arm"), job.get("seed")) for job in jobs}
        if (
            observed_jobs != expected_jobs
            or any(job.get("fold") != fold for job in jobs)
            or any(job.get("train_sequences") != 32 for job in jobs)
            or any(job.get("eval_sequences") != 8 for job in jobs)
        ):
            fold_receipts_semantic = False
    replay = gate_meta.get("weight_replay", {})
    checks["recorded_weight_replay"] = (
        replay.get("checks") == 30 and replay.get("max_abs_ttc_gap_s") == 0.0
    )
    if not all(checks.values()):
        failed_checks = sorted(name for name, passed in checks.items() if not passed)
        raise ValueError(f"gate evidence validation failed: {failed_checks}")
    return {
        "schema": "wp2_gate_validation_v1",
        "checks": checks,
        "gate_results_sha256": sha256(gate_results),
        "gate_predictions_sha256": prediction_hash,
        "gate_no_future_sha256": sha256(gate_no_future),
        "gate_manifest_sha256": sha256(gate_manifest),
        "inputs_sha256": actual_inputs,
        "fold_artifact_sha256": fold_hashes,
        "available_fold_receipts_semantic": fold_receipts_semantic,
        "available_fold_bytes_match_declared": fold_bytes_match_declared,
        "historical_execution_source_bound": False,
        "historical_weights_available": False,
        "historical_execution_source_note": (
            "The inherited gate did not record its Python/runtime source hashes and its five "
            "weight files are absent. Available fold predictions/receipts are non-authoritative "
            "copies and do not match the declared hashes; the tracked aggregate and its manifest "
            "do match. Current WP2 validation sources are bound in REPRODUCTION.json."
        ),
    }


def _selected(matrix: NDArray[Any], policy: str) -> NDArray[np.float64]:
    values = np.asarray(matrix, dtype=np.float64)
    if values.shape[0] != len(SEEDS):
        raise ValueError("prediction matrix must contain seeds 7, 13 and 21 in order")
    if policy == "MEAN_S7_S13_S21":
        return values.mean(axis=0)
    if policy == "SINGLE_S7":
        return values[0].copy()
    raise ValueError(f"unknown seed policy: {policy}")


def paired_contrast(
    candidate_mid: NDArray[Any],
    baseline_mid: NDArray[Any],
    bands: NDArray[Any],
    groups: NDArray[Any],
    mask: NDArray[Any],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired sequence bootstrap with weights renormalized over present bands."""
    candidate = np.asarray(candidate_mid, dtype=np.float64)
    baseline = np.asarray(baseline_mid, dtype=np.float64)
    target_band = np.asarray(bands, dtype=np.int64)
    use = np.asarray(mask, dtype=bool)
    if not (candidate.shape == baseline.shape == target_band.shape == use.shape):
        raise ValueError("contrast inputs must have the same one-dimensional shape")
    delta = candidate - baseline
    names, inverse = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    sums = np.zeros((len(names), len(BANDS)), dtype=np.float64)
    counts = np.zeros_like(sums)
    ok = use & np.isfinite(delta) & (target_band >= 0)
    np.add.at(sums, (inverse[ok], target_band[ok]), delta[ok])
    np.add.at(counts, (inverse[ok], target_band[ok]), 1.0)

    def aggregate(s: NDArray[Any], c: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any]]:
        with np.errstate(divide="ignore", invalid="ignore"):
            means = s / c
        present = c > 0
        weights = present * WEIGHT_VECTOR
        overall = np.nansum(np.where(present, means, 0.0) * WEIGHT_VECTOR, axis=-1) / np.sum(
            weights, axis=-1
        )
        return overall, means

    point, band_point = aggregate(sums.sum(axis=0), counts.sum(axis=0))
    draws = np.random.default_rng(seed).integers(0, len(names), (replicates, len(names)))
    distribution, band_distribution = aggregate(sums[draws].sum(axis=1), counts[draws].sum(axis=1))
    ci = np.nanquantile(distribution, [0.025, 0.975])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        band_ci = np.nanquantile(band_distribution, [0.025, 0.975], axis=0)
    return {
        "point": float(point),
        "ci95": [float(ci[0]), float(ci[1])],
        "band_point": {name: float(band_point[i]) for i, name in enumerate(BANDS)},
        "band_ci95": {
            name: [float(band_ci[0, i]), float(band_ci[1, i])] for i, name in enumerate(BANDS)
        },
        "rows": int(ok.sum()),
        "sequences": int((counts.sum(axis=1) > 0).sum()),
        "replicates": replicates,
        "seed": seed,
        "undefined_replicates": int((~np.isfinite(distribution)).sum()),
    }


def decide(overall: dict[str, Any], *, coverage_exact: bool, failures: int) -> dict[str, Any]:
    """Apply the fixed head-fold threshold and per-band regression veto."""
    worse = [name for name, interval in overall["band_ci95"].items() if interval[0] > 0.0]
    gates = {
        "overall_ci_upper_lt_minus_3": bool(overall["ci95"][1] < HEAD_FOLD_THRESHOLD),
        "no_significantly_worse_band": not worse,
        "coverage_exact": bool(coverage_exact),
        "zero_failures": failures == 0,
    }
    return {
        "passes": all(gates.values()),
        "verdict": "PASA" if all(gates.values()) else "NO_PASA",
        "gates": gates,
        "significantly_worse_bands": worse,
        "threshold_mid": HEAD_FOLD_THRESHOLD,
    }


def project_test_level(
    *,
    test_anchor: float,
    oof_baseline: float,
    delta_point: float,
    delta_ci: tuple[float, float],
    test_anchor_policy: str,
    oof_policy: str,
) -> dict[str, Any]:
    """Descriptive additive and level-ratio projections; never a test measurement."""
    if test_anchor_policy != oof_policy:
        return {
            "status": "SUPPRESSED_NONCOMPARABLE_MIXED_SEED_POLICY",
            "test_anchor_RGB_GEO_BAND": test_anchor,
            "test_anchor_policy": test_anchor_policy,
            "oof_policy": oof_policy,
            "descriptive_only": True,
            "private_test_opened": False,
            "reason": (
                "The public test anchor is S7 while the selected OOF comparator is a "
                "three-seed TTC mean; additive and level-ratio transfer are not comparable."
            ),
        }
    ratio = test_anchor / oof_baseline
    additive = [test_anchor + delta_ci[0], test_anchor + delta_ci[1]]
    scaled = [test_anchor + ratio * delta_ci[0], test_anchor + ratio * delta_ci[1]]
    return {
        "test_anchor_RGB_GEO_BAND": test_anchor,
        "test_anchor_policy": test_anchor_policy,
        "oof_policy": oof_policy,
        "status": "DESCRIPTIVE_COMPARABLE_POLICY",
        "oof_baseline": oof_baseline,
        "level_ratio": ratio,
        "additive_point": test_anchor + delta_point,
        "additive_ci95": additive,
        "ratio_scaled_point": test_anchor + ratio * delta_point,
        "ratio_scaled_ci95": scaled,
        "expected_range": [min(*additive, *scaled), max(*additive, *scaled)],
        "descriptive_only": True,
        "private_test_opened": False,
    }


def _score(prediction: NDArray[Any], truth: NDArray[Any]) -> dict[str, Any]:
    mid = row_mid(truth, prediction)
    official_failures = failed(prediction)
    invalid = ~np.isfinite(mid)
    return {
        "summary": summarize(truth, prediction),
        "mid": mid,
        "official_failures": int(official_failures.sum()),
        "invalid_mid": int(invalid.sum()),
        "total_failures": int((official_failures | invalid).sum()),
    }


def failure_records(
    tokens: NDArray[Any],
    groups: NDArray[Any],
    candidate: NDArray[Any],
    baseline: NDArray[Any],
    truth: NDArray[Any],
) -> list[list[Any]]:
    """Return every official failure or undefined MiD with its exact arm and reason."""
    records: list[list[Any]] = []
    for arm, prediction in (("candidate", candidate), ("baseline", baseline)):
        values = np.asarray(prediction, dtype=np.float64)
        official = failed(values)
        invalid = ~np.isfinite(row_mid(truth, values))
        for index in np.flatnonzero(official | invalid):
            reasons = []
            if official[index]:
                reasons.append("official_failure")
            if invalid[index]:
                reasons.append("undefined_mid")
            records.append(
                [
                    str(tokens[index]),
                    str(groups[index]),
                    arm,
                    float(values[index]),
                    "+".join(reasons),
                ]
            )
    return records


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def run(
    *,
    root: Path,
    protocol: Path,
    train_inputs: Path,
    robust_work: Path,
    baseline_jobs: Path,
    gate_predictions: Path,
    gate_results: Path,
    gate_no_future: Path,
    gate_manifest: Path,
    gate_work: Path,
    gate_content_work: Path,
    wp3_results: Path,
    wp3_manifest: Path,
    wp3_predictions: Path,
    docs: Path,
    artifacts: Path,
    replicates: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Run WP2 on frozen head-fold artifacts and write an auditable result bundle."""
    docs.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    wp3 = json.loads(wp3_results.read_text(encoding="utf-8"))
    wp3_validation = validate_wp3_evidence(
        wp3,
        results_path=wp3_results,
        manifest_path=wp3_manifest,
        predictions_path=wp3_predictions,
    )
    policy = str(wp3_validation["policy"])
    gate_meta = json.loads(gate_results.read_text(encoding="utf-8"))
    no_future = json.loads(gate_no_future.read_text(encoding="utf-8"))
    gate_validation = validate_gate_evidence(
        gate_meta,
        no_future,
        root=root,
        gate_results=gate_results,
        gate_predictions=gate_predictions,
        gate_no_future=gate_no_future,
        gate_manifest=gate_manifest,
        gate_work=gate_work,
        train_inputs=train_inputs,
        robust_work=robust_work,
        content_work=gate_content_work,
    )
    gate_receipt = artifacts / "GATE_VALIDATION.json"
    gate_receipt.write_text(
        json.dumps(gate_validation, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    reproduction = {
        "schema": "wp2_test_candidate_reproduction_v1",
        "runtime": {
            "python": platform.python_version(),
            "python_implementation": platform.python_implementation(),
            "numpy": np.__version__,
            "platform": sys.platform,
        },
        "config": {
            "seeds": list(SEEDS),
            "folds": list(FOLDS),
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_replicates": replicates,
            "head_fold_threshold": HEAD_FOLD_THRESHOLD,
            "threads": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
        },
        "executed_source_sha256": {
            "operational/test_candidate/evaluate.py": sha256(Path(__file__).resolve()),
            "operational/phase_geometry/metrics.py": sha256(
                root / "operational/phase_geometry/metrics.py"
            ),
            "operational/phase_geometry/geometry.py": sha256(
                root / "operational/phase_geometry/geometry.py"
            ),
            "operational/geometry_robust/robust.py": sha256(
                root / "operational/geometry_robust/robust.py"
            ),
        },
        "wp3_validation": wp3_validation,
        "gate_validation_sha256": sha256(gate_receipt),
    }
    reproduction_receipt = artifacts / "REPRODUCTION.json"
    reproduction_receipt.write_text(
        json.dumps(reproduction, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    train = _npz(train_inputs)
    robust_data = _npz(robust_work)
    gate = _npz(gate_predictions)

    tokens = train["sample_token"].astype(str)
    groups = train["group_id"].astype(str)
    truth = train["target_ttc"].astype(np.float64)
    folds = train["fold"].astype(np.int64)
    if not np.array_equal(tokens, gate["sample_token"].astype(str)):
        raise ValueError("gate sample tokens do not align with TRAIN40")
    if not np.array_equal(groups, gate["sequence_id"].astype(str)):
        raise ValueError("gate sequence ids do not align with TRAIN40")
    if not np.array_equal(truth, gate["truth_ttc"].astype(np.float64)):
        raise ValueError("gate targets do not align with TRAIN40")
    baseline = stitch_jobs(baseline_jobs, "RGB_GEO_BAND", SEEDS, folds)
    candidate_orig = _selected(gate["content_ttc"], policy)
    candidate_aug = _selected(gate["content_ttc_aug"], policy)
    baseline_orig = _selected(baseline["orig"], policy)
    baseline_aug = _selected(baseline["aug"], policy)
    candidate_score = _score(candidate_orig, truth)
    baseline_score = _score(baseline_orig, truth)
    candidate_aug_score = _score(candidate_aug, truth)
    baseline_aug_score = _score(baseline_aug, truth)
    bands = band_index(truth)

    g_raw = train["geometry_raw"]
    trunc = (geometry.raw_column(g_raw, "trunc_x_current") > 0) | (
        geometry.raw_column(g_raw, "trunc_y_current") > 0
    )
    sat = robust.raw_r_column(robust_data["r_short"], "sat") > 0
    sat_aug = robust.raw_r_column(robust_data["aug_r_short"], "sat") > 0
    active_gate = gate["unreliable"].astype(bool) & gate["content_valid"].astype(bool)
    masks = {
        "ALL": np.ones(len(truth), dtype=bool),
        "FREE": ~active_gate,
        "DIFFICULT": active_gate,
        "TRUNC": trunc,
        "NOTRUNC": ~trunc,
        "SAT_REAL": sat,
        "NOSAT": ~sat,
        "SYN_SAT": sat_aug,
        "SYN_NOSAT": ~sat_aug,
    }
    for index, name in enumerate(BANDS):
        masks[f"BAND_{name}"] = bands == index

    contrasts: dict[str, Any] = {}
    for name, mask in masks.items():
        synthetic = name.startswith("SYN_")
        c_mid = candidate_aug_score["mid"] if synthetic else candidate_score["mid"]
        b_mid = baseline_aug_score["mid"] if synthetic else baseline_score["mid"]
        contrasts[name] = paired_contrast(
            c_mid,
            b_mid,
            bands,
            groups,
            mask,
            replicates=replicates,
            seed=bootstrap_seed,
        )

    coverage_exact = bool(
        len(candidate_orig) == len(truth)
        and len(baseline_orig) == len(truth)
        and np.isfinite(candidate_orig).all()
        and np.isfinite(baseline_orig).all()
    )
    total_failures = candidate_score["total_failures"] + baseline_score["total_failures"]
    decision = decide(contrasts["ALL"], coverage_exact=coverage_exact, failures=total_failures)
    projection = project_test_level(
        test_anchor=TEST_ANCHOR,
        oof_baseline=baseline_score["summary"]["overall_MiD"],
        delta_point=contrasts["ALL"]["point"],
        delta_ci=tuple(contrasts["ALL"]["ci95"]),
        test_anchor_policy="SINGLE_S7",
        oof_policy=policy,
    )

    sequence_improvements = 0
    sequence_rows: list[list[Any]] = []
    for sequence in sorted(set(groups.tolist())):
        use = groups == sequence
        c_value = float(np.nanmean(candidate_score["mid"][use]))
        b_value = float(np.nanmean(baseline_score["mid"][use]))
        sequence_improvements += int(c_value < b_value)
        sequence_rows.append([sequence, int(use.sum()), c_value, b_value, c_value - b_value])

    prediction_artifact = artifacts / "OOF_PREDICTIONS.npz"
    np.savez_compressed(
        prediction_artifact,
        sample_token=tokens,
        sequence_id=groups,
        fold=folds,
        truth_ttc=truth,
        candidate_ttc=candidate_orig,
        baseline_ttc=baseline_orig,
        candidate_ttc_aug=candidate_aug,
        baseline_ttc_aug=baseline_aug,
        gate_active=active_gate,
        trunc=trunc,
        sat_real=sat,
        sat_synthetic=sat_aug,
    )
    source_paths = {
        "evaluator": Path(__file__).resolve(),
        "protocol": protocol,
        "train_inputs": train_inputs,
        "robust_work": robust_work,
        "gate_predictions": gate_predictions,
        "gate_results": gate_results,
        "gate_no_future": gate_no_future,
        "gate_manifest": gate_manifest,
        "gate_content_work": gate_content_work,
        "wp3_results": wp3_results,
        "wp3_manifest": wp3_manifest,
        "wp3_predictions": wp3_predictions,
        "gate_validation_receipt": gate_receipt,
        "reproduction_receipt": reproduction_receipt,
    }
    source_hashes = {name: sha256(path) for name, path in source_paths.items()}
    baseline_hashes = {
        path.name: sha256(path) for path in sorted(baseline_jobs.glob("RGB_GEO_BAND__F*__S*.npz"))
    }
    results = {
        "schema": "wp2_test_candidate_head_fold_v1",
        "status": "HEAD_ONLY_OOF",
        "candidate": "RGB_ROBUST_CS_GATE",
        "comparator": "RGB_GEO_BAND",
        "seed_policy": policy,
        "wp3_validated_mean": policy == "MEAN_S7_S13_S21",
        "rows": len(truth),
        "sequences": len(set(groups.tolist())),
        "candidate_score": candidate_score["summary"],
        "baseline_score": baseline_score["summary"],
        "support": {
            "coverage_exact": coverage_exact,
            "candidate_failures": candidate_score["total_failures"],
            "baseline_failures": baseline_score["total_failures"],
            "gate_active_rows": int(active_gate.sum()),
        },
        "counts": {name: int(mask.sum()) for name, mask in masks.items()},
        "contrasts": contrasts,
        "decision": decision,
        "projection": projection,
        "sequence_improvements": {
            "candidate_better": sequence_improvements,
            "total": len(set(groups.tolist())),
        },
        "integrity": {
            "source_sha256": source_hashes,
            "baseline_job_sha256": baseline_hashes,
            "prediction_artifact_sha256": sha256(prediction_artifact),
            "inherited_no_future_passes": True,
            "gate_head_only_oof": True,
            "gate_validation_receipt_sha256": sha256(gate_receipt),
            "reproduction_receipt_sha256": sha256(reproduction_receipt),
            "wp3_validation": wp3_validation,
        },
        "forbidden": {
            "private_test_opened": False,
            "fcwd_opened": False,
            "package_created": False,
            "submission_contacted": False,
        },
        "limitations": [
            "RGB/event producers may have seen evaluated TRAIN40 sequences; only heads are OOF.",
            "TRAIN40 is exposed development data and does not confirm generalization.",
            "The mixed-policy test-level projection is suppressed as non-comparable.",
        ],
    }
    results_path = docs / "RESULTS.json"
    results_path.write_text(
        json.dumps(json_safe(results), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _write_csv(
        docs / "STRATA.csv",
        ["stratum", "rows", "sequences", "delta", "ci95_low", "ci95_high"],
        [
            [name, value["rows"], value["sequences"], value["point"], *value["ci95"]]
            for name, value in contrasts.items()
        ],
    )
    _write_csv(
        docs / "BANDS.csv",
        ["band", "delta", "ci95_low", "ci95_high"],
        [
            [name, contrasts["ALL"]["band_point"][name], *contrasts["ALL"]["band_ci95"][name]]
            for name in BANDS
        ],
    )
    _write_csv(
        docs / "PER_SEQUENCE.csv",
        ["sequence_id", "rows", "candidate_mean_mid", "baseline_mean_mid", "delta"],
        sequence_rows,
    )
    failures = failure_records(tokens, groups, candidate_orig, baseline_orig, truth)
    _write_csv(
        docs / "FAILURES.csv",
        ["sample_token", "sequence_id", "arm", "prediction_ttc", "reason"],
        failures,
    )
    write_report(results, docs / "REPORT.md")
    manifest = {
        "schema": "wp2_test_candidate_manifest_v1",
        "files": {
            str(
                path.relative_to(docs.parent.parent.parent)
                if docs.parent.parent.parent in path.parents
                else path
            ): {
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in (
                protocol,
                results_path,
                docs / "REPORT.md",
                docs / "STRATA.csv",
                docs / "BANDS.csv",
                docs / "PER_SEQUENCE.csv",
                docs / "FAILURES.csv",
                prediction_artifact,
                gate_receipt,
                reproduction_receipt,
            )
        },
    }
    (artifacts / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return results


def _fmt(value: float) -> str:
    return "N/D" if not math.isfinite(value) else f"{value:+.2f}"


def write_report(results: dict[str, Any], path: Path) -> None:
    """Render the Spanish WP2 report strictly from RESULTS.json-compatible data."""
    overall = results["contrasts"]["ALL"]
    lines = [
        "# WP2 · Candidato fijo en pliegues de cabeza",
        "",
        f"Veredicto prerregistrado: **{results['decision']['verdict']}**. No se abrió Test12, "
        "no se creó ZIP y no se contactó CodaBench.",
        "",
        "La medición es OOF sólo a nivel de cabeza: los productores RGB/evento congelados "
        "pueden haber visto las secuencias TRAIN40 evaluadas. WP1 no entregó productores "
        "exteriores consumibles, por lo que se aplicó el umbral endurecido de −3,0 MiD.",
        "",
        f"Política de semillas fijada por WP3: `{results['seed_policy']}`. Candidato "
        f"{results['candidate_score']['overall_MiD']:.2f}; comparador "
        f"{results['baseline_score']['overall_MiD']:.2f}; Δ Overall "
        f"{overall['point']:+.2f} [{overall['ci95'][0]:+.2f}, {overall['ci95'][1]:+.2f}].",
        "",
        "## Controles por banda",
        "",
        "| Banda | Δ MiD | IC 95 % |",
        "|---|---:|---:|",
    ]
    for band in BANDS:
        point = overall["band_point"][band]
        interval = overall["band_ci95"][band]
        lines.append(f"| {band} | {_fmt(point)} | [{_fmt(interval[0])}, {_fmt(interval[1])}] |")
    lines += [
        "",
        "## Estratos",
        "",
        "| Estrato | Filas | Secuencias | Δ Overall [IC 95 %] |",
        "|---|---:|---:|---:|",
    ]
    for name in (
        "ALL",
        "FREE",
        "DIFFICULT",
        "TRUNC",
        "NOTRUNC",
        "SAT_REAL",
        "NOSAT",
        "SYN_SAT",
        "SYN_NOSAT",
    ):
        value = results["contrasts"][name]
        lines.append(
            f"| {name} | {value['rows']:,} | {value['sequences']} | "
            f"{value['point']:+.2f} [{value['ci95'][0]:+.2f}, {value['ci95'][1]:+.2f}] |"
        )
    lines += [
        "",
        "## Proyección descriptiva",
        "",
        "**Suprimida por no comparabilidad.** El ancla pública 23,47 corresponde a S7, "
        "mientras que el comparador OOF usa la media TTC de S7/S13/S21. No se publica "
        "rango aditivo ni escalado mezclando esas políticas. No participa en la decisión.",
        "",
        "## Integridad y límites",
        "",
        f"Cobertura exacta: {results['support']['coverage_exact']}; fallos candidato/base: "
        f"{results['support']['candidate_failures']}/{results['support']['baseline_failures']}; "
        f"secuencias con mejora: {results['sequence_improvements']['candidate_better']}/"
        f"{results['sequence_improvements']['total']}.",
        "",
        "Las tablas proceden de `RESULTS.json`; `STRATA.csv`, `BANDS.csv`, "
        "`PER_SEQUENCE.csv`, las predicciones OOF y el manifiesto conservan la evidencia. "
        "No se afirma generalización ni estado del arte con esta medición.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--protocol", type=Path, default=Path("docs/sota_20261121/test_candidate/PROTOCOL.md")
    )
    parser.add_argument(
        "--train-inputs",
        type=Path,
        default=Path("artifacts/sota_20261118/geometry/work/train_inputs.npz"),
    )
    parser.add_argument(
        "--robust-work",
        type=Path,
        default=Path("artifacts/sota_20261118/geometry_robust/work/robust_work.npz"),
    )
    parser.add_argument(
        "--baseline-jobs",
        type=Path,
        default=Path("artifacts/sota_20261118/saturation_scale/work/jobs"),
    )
    parser.add_argument(
        "--gate-predictions",
        type=Path,
        default=Path("docs/sota_20261121/reliability_gate/PREDICTIONS.npz"),
    )
    parser.add_argument(
        "--gate-results",
        type=Path,
        default=Path("docs/sota_20261121/reliability_gate/RESULTS.json"),
    )
    parser.add_argument(
        "--gate-no-future",
        type=Path,
        default=Path("docs/sota_20261121/reliability_gate/NO_FUTURE.json"),
    )
    parser.add_argument(
        "--gate-manifest",
        type=Path,
        default=Path("docs/sota_20261121/reliability_gate/ARTIFACT_MANIFEST.json"),
    )
    parser.add_argument(
        "--gate-work",
        type=Path,
        default=Path("artifacts/sota_20261121/reliability_gate"),
    )
    parser.add_argument(
        "--gate-content-work",
        type=Path,
        default=Path("artifacts/sota_20261118/saturation_scale/work/content_work.npz"),
    )
    parser.add_argument(
        "--wp3-results", type=Path, default=Path("docs/sota_20261121/head_ideas/RESULTS.json")
    )
    parser.add_argument(
        "--wp3-manifest",
        type=Path,
        default=Path("artifacts/sota_20261121/head_ideas/MANIFEST.json"),
    )
    parser.add_argument(
        "--wp3-predictions",
        type=Path,
        default=Path("artifacts/sota_20261121/head_ideas/OOF_PREDICTIONS.parquet"),
    )
    parser.add_argument("--docs", type=Path, default=Path("docs/sota_20261121/test_candidate"))
    parser.add_argument(
        "--artifacts", type=Path, default=Path("artifacts/sota_20261121/test_candidate")
    )
    args = parser.parse_args()
    result = run(
        root=args.root.resolve(),
        protocol=args.protocol.resolve(),
        train_inputs=args.train_inputs.resolve(),
        robust_work=args.robust_work.resolve(),
        baseline_jobs=args.baseline_jobs.resolve(),
        gate_predictions=args.gate_predictions.resolve(),
        gate_results=args.gate_results.resolve(),
        gate_no_future=args.gate_no_future.resolve(),
        gate_manifest=args.gate_manifest.resolve(),
        gate_work=args.gate_work.resolve(),
        gate_content_work=args.gate_content_work.resolve(),
        wp3_results=args.wp3_results.resolve(),
        wp3_manifest=args.wp3_manifest.resolve(),
        wp3_predictions=args.wp3_predictions.resolve(),
        docs=args.docs.resolve(),
        artifacts=args.artifacts.resolve(),
    )
    print(
        json.dumps(
            json_safe(
                {
                    "decision": result["decision"],
                    "seed_policy": result["seed_policy"],
                    "overall": result["contrasts"]["ALL"],
                    "projection": result["projection"],
                }
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
