"""Evaluate the frozen agreement filter on the already aligned dev32 OOF rows."""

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

FloatArray = NDArray[np.float64]


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of *path*."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_protocol(path: Path, expected_sha256: str) -> dict[str, Any]:
    """Load the protocol only when it matches the pre-scoring freeze."""
    if sha256(path) != expected_sha256.lower():
        raise ValueError("protocol SHA-256 differs from the frozen receipt")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_SCORING":
        raise ValueError("protocol was not frozen before scoring")
    return protocol


def agreement_mask(rgb: FloatArray, boost: FloatArray, maximum_ratio: float) -> NDArray[np.bool_]:
    """Return the single frozen same-sign and magnitude-ratio agreement filter."""
    rgb = np.asarray(rgb, dtype=np.float64)
    boost = np.asarray(boost, dtype=np.float64)
    valid = ((rgb < 0) | (rgb > metrics.DT)) & ((boost < 0) | (boost > metrics.DT))
    same_sign = np.signbit(rgb) == np.signbit(boost)
    minimum = np.minimum(np.abs(rgb), np.abs(boost))
    ratio = np.maximum(np.abs(rgb), np.abs(boost)) / minimum
    return valid & same_sign & (ratio <= maximum_ratio)


def phase_blend(rgb: FloatArray, boost: FloatArray) -> FloatArray:
    """Apply exactly the existing fixed 75/25 blend in official phase."""
    phase = 0.75 * metrics.ttc_to_phase(rgb) + 0.25 * metrics.ttc_to_phase(boost)
    return metrics.phase_to_ttc(phase)


def _draws(groups: NDArray[np.str_], replicates: int, seed: int) -> NDArray[np.int64]:
    names = np.unique(groups.astype(str))
    return np.random.default_rng(seed).integers(0, len(names), (replicates, len(names)))


def _overall_distribution(
    truth: FloatArray,
    prediction: FloatArray,
    groups: NDArray[np.str_],
    draws: NDArray[np.int64],
) -> FloatArray:
    sums, counts, _ = metrics.cluster_sums(
        metrics.row_mid(truth, prediction), metrics.band_index(truth), groups
    )
    return (sums[draws].sum(1) / counts[draws].sum(1)) @ metrics.WEIGHT_VECTOR


def _pooled_mean_distribution(
    values: FloatArray, groups: NDArray[np.str_], draws: NDArray[np.int64]
) -> FloatArray:
    names, inverse = np.unique(groups.astype(str), return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(names))
    counts = np.bincount(inverse, minlength=len(names))
    return sums[draws].sum(1) / counts[draws].sum(1)


def _band_report(
    truth: FloatArray,
    control: FloatArray,
    candidate: FloatArray,
    unfiltered: FloatArray,
    groups: NDArray[np.str_],
    draws: NDArray[np.int64],
    activated: NDArray[np.bool_],
) -> dict[str, Any]:
    bands = metrics.band_index(truth)
    output: dict[str, Any] = {}
    for index, name in enumerate(metrics.BANDS):
        member = bands == index
        mid_control = metrics.row_mid(truth, control)
        mid_candidate = metrics.row_mid(truth, candidate)
        mid_unfiltered = metrics.row_mid(truth, unfiltered)
        mid_delta = mid_candidate - mid_control
        mae_control = np.abs(truth - control)
        mae_candidate = np.abs(truth - candidate)
        mae_unfiltered = np.abs(truth - unfiltered)
        # Whole-sequence paired bootstrap, restricted to the official target band.
        mid_dist = _pooled_mean_distribution(mid_delta[member], groups[member], draws)
        mae_dist = _pooled_mean_distribution(
            (mae_candidate - mae_control)[member], groups[member], draws
        )
        output[name] = {
            "rows": int(member.sum()),
            "activated_queries": int((member & activated).sum()),
            "activation_rate": float(activated[member].mean()),
            "MiD": {
                "rgb_control": float(np.mean(mid_control[member])),
                "agreement_candidate": float(np.mean(mid_candidate[member])),
                "unfiltered_blend_descriptive": float(np.mean(mid_unfiltered[member])),
                "delta_candidate_minus_rgb": float(np.mean(mid_delta[member])),
                "paired_ci95": np.quantile(mid_dist, [0.025, 0.975]).tolist(),
            },
            "MAE_seconds": {
                "rgb_control": float(np.mean(mae_control[member])),
                "agreement_candidate": float(np.mean(mae_candidate[member])),
                "unfiltered_blend_descriptive": float(np.mean(mae_unfiltered[member])),
                "delta_candidate_minus_rgb": float(
                    np.mean((mae_candidate - mae_control)[member])
                ),
                "paired_ci95": np.quantile(mae_dist, [0.025, 0.975]).tolist(),
            },
        }
    return output


def execute(
    protocol: dict[str, Any], aligned_path: Path, truth_path: Path
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Run the one frozen filter without fitting, tuning, or cohort expansion."""
    frozen = protocol["filter"]
    if frozen != {
        "same_sign_required": True,
        "maximum_magnitude_ratio": 2.0,
        "on_agreement": "phase_blend_rgb_0.75_boost_0.25",
        "otherwise": "rgb",
    }:
        raise ValueError("only the user-frozen agreement rule is allowed")
    with np.load(aligned_path, allow_pickle=False) as archive:
        expected = {
            "sample_token",
            "sequence_id",
            "fold",
            "baseline_rgb",
            "clean_boost",
            "blend",
        }
        if set(archive.files) != expected:
            raise ValueError("unexpected aligned dev32 archive schema")
        tokens = archive["sample_token"].astype(str)
        groups = archive["sequence_id"].astype(str)
        folds = np.asarray(archive["fold"], dtype=np.int64)
        rgb = np.asarray(archive["baseline_rgb"], dtype=np.float64)
        boost = np.asarray(archive["clean_boost"], dtype=np.float64)
        prior_unfiltered = np.asarray(archive["blend"], dtype=np.float64)
    with np.load(truth_path, allow_pickle=False) as archive:
        truth_tokens = archive["sample_token"].astype(str)
        truth_groups = archive["sequence_id"].astype(str)
        truth = np.asarray(archive["truth_ttc"], dtype=np.float64)
    if len(tokens) != 69_448 or len(np.unique(groups)) != 32 or set(folds) != set(range(5)):
        raise ValueError("expected only the aligned dev32 OOF population")
    truth_index = pd.Index(truth_tokens)
    positions = truth_index.get_indexer(tokens)
    if (positions < 0).any() or not truth_index.is_unique or len(truth_tokens) != len(tokens):
        raise ValueError("truth and prediction dev32 token coverage differs")
    truth_groups = truth_groups[positions]
    truth = truth[positions]
    if not np.array_equal(groups, truth_groups):
        raise ValueError("truth and prediction dev32 sequence alignment differs")
    if len(set(tokens.tolist())) != len(tokens):
        raise ValueError("duplicate dev32 token")
    unfiltered = phase_blend(rgb, boost)
    if not np.array_equal(unfiltered, prior_unfiltered):
        np.testing.assert_allclose(unfiltered, prior_unfiltered, rtol=0.0, atol=1e-12)
    activated = agreement_mask(rgb, boost, float(frozen["maximum_magnitude_ratio"]))
    candidate = np.where(activated, unfiltered, rgb)

    bootstrap = protocol["bootstrap"]
    draws = _draws(groups, int(bootstrap["replicates"]), int(bootstrap["seed"]))
    rgb_dist = _overall_distribution(truth, rgb, groups, draws)
    candidate_dist = _overall_distribution(truth, candidate, groups, draws)
    mid_delta_dist = candidate_dist - rgb_dist
    mae_delta_rows = np.abs(truth - candidate) - np.abs(truth - rgb)
    mae_delta_dist = _pooled_mean_distribution(mae_delta_rows, groups, draws)

    def summary(prediction: FloatArray) -> dict[str, Any]:
        return dict(
            metrics.summarize(truth, prediction),
            mae=float(np.mean(np.abs(truth - prediction))),
            failures=int(metrics.failed(prediction).sum()),
        )

    control = summary(rgb)
    filtered = summary(candidate)
    descriptive = summary(unfiltered)
    mid_ci = np.quantile(mid_delta_dist, [0.025, 0.975])
    mae_ci = np.quantile(mae_delta_dist, [0.025, 0.975])

    # The RGB and unfiltered anchors were already checked with the pinned official scorer.
    # Matching them proves identical row semantics before applying the deterministic filter.
    anchors = protocol["official_parity_anchors"]
    parity_differences = {
        "rgb_overall_MiD": abs(control["overall_MiD"] - float(anchors["rgb_overall_MiD"])),
        "rgb_MAE": abs(control["mae"] - float(anchors["rgb_MAE"])),
        "unfiltered_overall_MiD": abs(
            descriptive["overall_MiD"] - float(anchors["unfiltered_overall_MiD"])
        ),
        "unfiltered_MAE": abs(descriptive["mae"] - float(anchors["unfiltered_MAE"])),
    }
    parity_max = max(parity_differences.values())
    if parity_max > 1e-12:
        raise ValueError(f"official parity anchor differs: {parity_max}")
    same_coverage = all(len(x) == len(truth) for x in (rgb, boost, unfiltered, candidate))
    no_failures = filtered["failures"] == 0 and filtered["invalid_mid"] == 0
    passed = bool(same_coverage and no_failures and mid_ci[1] < 0 and mae_ci[1] < 0)
    result = {
        "schema": "phase_ttc_agreement_blend_results_v1",
        "status": "COMPLETE",
        "classification": "independent_exploratory_follow_up_on_already_observed_dev32",
        "population": {
            "rows": len(tokens),
            "sequences": len(np.unique(groups)),
            "folds": sorted(set(folds.tolist())),
            "partition": "dev32_already_aligned_only",
            "other_cohorts_opened": 0,
        },
        "activation": {
            "queries": int(activated.sum()),
            "rate": float(activated.mean()),
            "fallback_to_rgb_queries": int((~activated).sum()),
        },
        "rgb_control": control,
        "agreement_filtered_candidate": filtered,
        "unfiltered_blend_75_25_descriptive_only": descriptive,
        "primary_paired_delta_candidate_minus_rgb": {
            "overall_MiD": float(filtered["overall_MiD"] - control["overall_MiD"]),
            "overall_MiD_ci95": mid_ci.tolist(),
            "MAE_seconds": float(filtered["mae"] - control["mae"]),
            "MAE_seconds_ci95": mae_ci.tolist(),
        },
        "errors_by_official_band": _band_report(
            truth, rgb, candidate, unfiltered, groups, draws, activated
        ),
        "official_parity": {
            "status": "PASS",
            "method": (
                "pinned_vectorized_official_semantics_plus_previously_official_checked_"
                "frozen_anchors"
            ),
            "anchor_absolute_differences": parity_differences,
            "maximum_absolute_difference": parity_max,
            "tolerance": 1e-12,
        },
        "gates": {
            "same_coverage": bool(same_coverage),
            "zero_failures_and_invalid_mid": bool(no_failures),
            "overall_MiD_ci95_upper_below_zero": bool(mid_ci[1] < 0),
            "MAE_ci95_upper_below_zero": bool(mae_ci[1] < 0),
            "passed": passed,
        },
        "lineage": {
            "token_alignment_exact": True,
            "sequence_alignment_exact": True,
            "fold_alignment_confirmed": True,
            "truth_source_contains_dev32_only": True,
        },
    }
    arrays: dict[str, NDArray[Any]] = {
        "sample_token": tokens,
        "sequence_id": groups,
        "fold": folds,
        "truth_ttc": truth,
        "rgb_control": rgb,
        "clean_boost": boost,
        "agreement_activated": activated,
        "agreement_candidate": candidate,
        "unfiltered_blend_descriptive": unfiltered,
    }
    return result, arrays


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--aligned-dev32", type=Path, required=True)
    parser.add_argument("--truth-dev32", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol, args.protocol_sha256)
    result, arrays = execute(protocol, args.aligned_dev32, args.truth_dev32)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions = args.output_dir / "PREDICTIONS.npz"
    np.savez_compressed(predictions, **arrays)
    result["hashes"] = {
        "protocol": sha256(args.protocol),
        "aligned_dev32": sha256(args.aligned_dev32),
        "truth_dev32": sha256(args.truth_dev32),
        "predictions": sha256(predictions),
    }
    (args.output_dir / "RESULTS.json").write_text(
        json.dumps(metrics.json_safe(result), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"activation": result["activation"], "gates": result["gates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

