"""Evaluate the fixed 75% RGB + 25% clean geometry-boost blend on dev32."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from operational.phase_geometry import metrics


def sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_protocol(path: Path, expected_sha256: str) -> dict[str, Any]:
    """Load only the externally sealed preregistration."""
    if sha256(path) != expected_sha256.lower():
        raise ValueError("protocol SHA-256 differs from the preregistered seal")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("status") != "FROZEN_BEFORE_SCORING":
        raise ValueError("protocol is not frozen before scoring")
    return value


def lineage(
    rgb_path: Path, boost_path: Path, source_path: Path, partition_path: Path
) -> tuple[
    NDArray[np.str_], NDArray[np.str_], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]
]:
    """Prove exact token/group/fold alignment, then return both predictions."""
    partition = json.loads(partition_path.read_text(encoding="utf-8"))
    development = set(map(str, partition["development_sequence_ids"]))
    sealed = set(map(str, partition["sealed_sequence_ids"]))
    if len(development) != 32 or len(sealed) != 8 or development & sealed:
        raise ValueError("expected disjoint dev32/sealed8 partition")
    with np.load(source_path, allow_pickle=False) as source:
        groups_all = source["group_id"].astype(str)
        keep = np.isin(groups_all, sorted(development))
        tokens = source["sample_token"][keep].astype(str)
        groups = groups_all[keep]
        folds = np.asarray(source["fold"][keep], dtype=np.int64)
    if len(tokens) != 69_448 or len(set(tokens)) != len(tokens):
        raise ValueError("unexpected compact-source dev32 token coverage")
    if set(groups) != development or set(folds.tolist()) != {0, 1, 2, 3, 4}:
        raise ValueError("unexpected development group/fold lineage")
    with np.load(boost_path, allow_pickle=False) as boost:
        if set(boost.files) != {
            "clean_candidate",
            "clean_control",
            "jitter5_candidate",
            "jitter5_control",
        }:
            raise ValueError("unexpected boost archive schema")
        clean_boost = np.asarray(boost["clean_candidate"], dtype=np.float64)
    if clean_boost.shape != tokens.shape or not np.isfinite(clean_boost).all():
        raise ValueError("boost coverage is incomplete")
    with np.load(rgb_path, allow_pickle=False) as rgb:
        rgb_tokens = rgb["sample_token"].astype(str)
        rgb_groups = rgb["sequence_id"].astype(str)
        rgb_prediction = np.asarray(rgb["baseline"], dtype=np.float64)
    index = pd.Index(tokens)
    positions = index.get_indexer(rgb_tokens)
    if (positions < 0).any() or len(set(rgb_tokens)) != len(rgb_tokens):
        raise ValueError("RGB tokens are missing or duplicated in boost lineage")
    if len(positions) != len(tokens) or not np.array_equal(groups[positions], rgb_groups):
        raise ValueError("RGB and boost sequence lineage differs")
    return rgb_tokens, rgb_groups, folds[positions], rgb_prediction, clean_boost[positions]


def _distribution(
    truth: NDArray[np.float64],
    prediction: NDArray[np.float64],
    groups: NDArray[np.str_],
    draws: NDArray[np.int64],
) -> NDArray[np.float64]:
    sums, counts, _ = metrics.cluster_sums(
        metrics.row_mid(truth, prediction), metrics.band_index(truth), groups
    )
    return (sums[draws].sum(1) / counts[draws].sum(1)) @ metrics.WEIGHT_VECTOR


def _band_distribution(
    truth: NDArray[np.float64],
    prediction: NDArray[np.float64],
    groups: NDArray[np.str_],
    draws: NDArray[np.int64],
    band: int,
) -> NDArray[np.float64]:
    sums, counts, _ = metrics.cluster_sums(
        metrics.row_mid(truth, prediction), metrics.band_index(truth), groups
    )
    return sums[draws][:, :, band].sum(1) / counts[draws][:, :, band].sum(1)


def _mean_distribution(
    values: NDArray[np.float64], groups: NDArray[np.str_], draws: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Bootstrap the pooled row mean by whole sequence."""
    names, inverse = np.unique(groups.astype(str), return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(names))
    counts = np.bincount(inverse, minlength=len(names))
    return sums[draws].sum(1) / counts[draws].sum(1)


def execute(
    protocol: dict[str, Any],
    rgb_path: Path,
    boost_path: Path,
    source_path: Path,
    partition_path: Path,
    annotations_path: Path,
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Run the frozen contrast without tuning or fallback."""
    tokens, groups, folds, rgb, boost = lineage(rgb_path, boost_path, source_path, partition_path)
    annotation = pd.read_parquet(
        annotations_path,
        columns=["sample_token", "sequence_id", "ttc"],
        filters=[("sequence_id", "in", sorted(set(groups.tolist())))],
    ).set_index("sample_token")
    aligned = annotation.loc[tokens]
    if not np.array_equal(aligned["sequence_id"].to_numpy(str), groups):
        raise ValueError("annotation token/sequence alignment differs")
    truth = aligned["ttc"].to_numpy(np.float64)
    rgb_weight = float(protocol["blend"]["rgb_weight"])
    boost_weight = float(protocol["blend"]["boost_weight"])
    if (rgb_weight, boost_weight) != (0.75, 0.25):
        raise ValueError("only the preregistered 75/25 blend is allowed")
    blend_phase = rgb_weight * metrics.ttc_to_phase(rgb) + boost_weight * metrics.ttc_to_phase(
        boost
    )
    blend = metrics.phase_to_ttc(blend_phase)
    sequence_ids = sorted(set(groups.tolist()))
    draws = np.random.default_rng(int(protocol["bootstrap"]["seed"])).integers(
        0, len(sequence_ids), (int(protocol["bootstrap"]["replicates"]), len(sequence_ids))
    )
    base_dist = _distribution(truth, rgb, groups, draws)
    blend_dist = _distribution(truth, blend, groups, draws)
    base_critical = _band_distribution(truth, rgb, groups, draws, 0)
    blend_critical = _band_distribution(truth, blend, groups, draws, 0)
    delta = blend_dist - base_dist
    critical_delta = blend_critical - base_critical
    mae_row_delta = np.abs(truth - blend) - np.abs(truth - rgb)
    mae_delta_distribution = _mean_distribution(mae_row_delta, groups, draws)
    baseline = dict(
        metrics.summarize(truth, rgb),
        mae=float(np.mean(np.abs(truth - rgb))),
        failures=int(metrics.failed(rgb).sum()),
    )
    candidate = dict(
        metrics.summarize(truth, blend),
        mae=float(np.mean(np.abs(truth - blend))),
        failures=int(metrics.failed(blend).sum()),
    )
    ci = np.quantile(delta, [0.025, 0.975])
    critical_ci = np.quantile(critical_delta, [0.025, 0.975])
    same_coverage = len(truth) == len(rgb) == len(boost) == len(blend) and np.isfinite(blend).all()
    no_excess = (
        candidate["failures"] <= baseline["failures"]
        and candidate["invalid_mid"] <= baseline["invalid_mid"]
    )
    result = {
        "schema": "phase_ttc_boost_rgb_blend_results_v1",
        "status": "COMPLETE",
        "population": {
            "rows": len(truth),
            "sequences": len(sequence_ids),
            "folds": sorted(set(folds.tolist())),
            "partition": "dev32",
        },
        "baseline_rgb_unchanged": baseline,
        "candidate_blend_75_25": candidate,
        "delta_candidate_minus_baseline": {
            "overall_MiD": float(candidate["overall_MiD"] - baseline["overall_MiD"]),
            "ci95": ci.tolist(),
            "mae": float(candidate["mae"] - baseline["mae"]),
            "mae_ci95": np.quantile(mae_delta_distribution, [0.025, 0.975]).tolist(),
        },
        "critical_band": {
            "baseline_MiDc": float(baseline["MiDc"]),
            "candidate_MiDc": float(candidate["MiDc"]),
            "delta_MiDc": float(candidate["MiDc"] - baseline["MiDc"]),
            "ci95": critical_ci.tolist(),
        },
        "gates": {
            "same_coverage": bool(same_coverage),
            "zero_excess_failures_or_invalid": bool(no_excess),
            "overall_ci95_upper_below_zero": bool(ci[1] < 0),
            "passed": bool(same_coverage and no_excess and ci[1] < 0),
        },
        "lineage": {
            "token_alignment_exact": True,
            "sequence_alignment_exact": True,
            "fold_alignment_confirmed": True,
        },
    }
    return result, {
        "sample_token": tokens,
        "sequence_id": groups,
        "fold": folds,
        "baseline_rgb": rgb,
        "clean_boost": boost,
        "blend": blend,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--boost", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol, args.protocol_sha256)
    result, arrays = execute(
        protocol, args.rgb, args.boost, args.source, args.partition, args.annotations
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.output_dir / "PREDICTIONS.npz"
    np.savez_compressed(prediction_path, **arrays)
    result["hashes"] = {
        name: sha256(path)
        for name, path in {
            "protocol": args.protocol,
            "rgb": args.rgb,
            "boost": args.boost,
            "source": args.source,
            "partition": args.partition,
            "annotations": args.annotations,
            "predictions": prediction_path,
        }.items()
    }
    (args.output_dir / "RESULTS.json").write_text(
        json.dumps(metrics.json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "gates": result["gates"],
                "delta": result["delta_candidate_minus_baseline"],
                "critical_band": result["critical_band"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
