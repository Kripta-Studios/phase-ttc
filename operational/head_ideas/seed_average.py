"""Statistical core for the WP3 three-seed prediction-average experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from operational.phase_geometry.metrics import BAND_WEIGHTS, BANDS, failed, row_mid


def stitch_oof(jobs: Path, arm: str, seed: int, expected_fold: NDArray[Any]) -> NDArray[np.float64]:
    """Stitch existing held-out jobs after checking exact row/fold ownership."""
    folds = np.asarray(expected_fold)
    output = np.full(len(folds), np.nan, dtype=np.float64)
    seen = np.zeros(len(folds), dtype=bool)
    for fold in sorted(np.unique(folds).tolist()):
        path = jobs / f"{arm}__F{int(fold)}__S{seed}.npz"
        with np.load(path, allow_pickle=False) as archive:
            rows = np.asarray(archive["rows"], dtype=np.int64)
            values = np.asarray(archive["ttc_orig"], dtype=np.float64)
        if rows.ndim != 1 or values.shape != rows.shape:
            raise ValueError(f"{path.name}: rows and ttc_orig must be equal 1-D arrays")
        if ((rows < 0) | (rows >= len(folds))).any():
            raise ValueError(f"{path.name}: row outside population")
        if len(np.unique(rows)) != len(rows) or seen[rows].any():
            raise ValueError(f"{path.name}: duplicate OOF row")
        if not np.all(folds[rows] == fold):
            raise ValueError(f"{path.name}: row does not belong to fold {fold}")
        if not np.isfinite(values).all():
            raise ValueError(f"{path.name}: non-finite OOF prediction")
        output[rows] = values
        seen[rows] = True
    if not seen.all():
        raise ValueError(f"{arm} seed {seed}: incomplete OOF coverage")
    return output


def mean_ttc(predictions: NDArray[Any]) -> NDArray[np.float64]:
    """Return the row-wise arithmetic mean of finite seed TTC predictions."""
    values = np.asarray(predictions, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or not np.isfinite(values).all():
        raise ValueError("predictions must be a finite [seeds, rows] array with >=2 seeds")
    return values.mean(axis=0)


def _overall(means: NDArray[Any], present: NDArray[Any]) -> NDArray[np.float64]:
    weights = np.asarray([BAND_WEIGHTS[b] for b in BANDS], dtype=np.float64)
    active = np.asarray(present, dtype=bool)
    weighted = np.where(active, means, 0.0) * weights
    denominator = (active * weights).sum(axis=-1)
    numerator = weighted.sum(axis=-1)
    output = np.full(np.shape(numerator), np.nan, dtype=np.float64)
    np.divide(numerator, denominator, out=output, where=denominator > 0)
    return output


def paired_sequence_bootstrap(
    delta_mid: NDArray[Any],
    bands: NDArray[Any],
    groups: NDArray[Any],
    mask: NDArray[np.bool_],
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """Bootstrap a paired MiD difference by resampling complete sequences."""
    values = np.asarray(delta_mid, dtype=np.float64)
    band_values = np.asarray(bands, dtype=np.int64)
    group_values = np.asarray(groups).astype(str)
    keep = np.asarray(mask, dtype=bool)
    if not (values.shape == band_values.shape == group_values.shape == keep.shape):
        raise ValueError("delta, bands, groups and mask must have identical shape")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    names, inverse = np.unique(group_values, return_inverse=True)
    sums = np.zeros((len(names), len(BANDS)), dtype=np.float64)
    counts = np.zeros_like(sums)
    valid = keep & np.isfinite(values) & (band_values >= 0) & (band_values < len(BANDS))
    np.add.at(sums, (inverse[valid], band_values[valid]), values[valid])
    np.add.at(counts, (inverse[valid], band_values[valid]), 1.0)
    if not valid.any():
        raise ValueError("masked population has no finite scored rows")
    draws = np.random.default_rng(seed).integers(0, len(names), (replicates, len(names)))
    draw_sums = sums[draws].sum(axis=1)
    draw_counts = counts[draws].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        draw_means = draw_sums / draw_counts
        point_means = sums.sum(axis=0) / counts.sum(axis=0)
    distribution = _overall(draw_means, draw_counts > 0)
    point = float(_overall(point_means, counts.sum(axis=0) > 0))
    finite_distribution = distribution[np.isfinite(distribution)]
    interval = (
        np.quantile(finite_distribution, [0.025, 0.975])
        if len(finite_distribution)
        else np.asarray([np.nan, np.nan])
    )
    band_intervals = np.full((2, len(BANDS)), np.nan)
    for index in range(len(BANDS)):
        finite_band = draw_means[np.isfinite(draw_means[:, index]), index]
        if len(finite_band):
            band_intervals[:, index] = np.quantile(finite_band, [0.025, 0.975])
    return {
        "point": point,
        "ci95": [float(interval[0]), float(interval[1])],
        "band_point": {b: float(point_means[i]) for i, b in enumerate(BANDS)},
        "band_ci95": {
            b: [float(band_intervals[0, i]), float(band_intervals[1, i])]
            for i, b in enumerate(BANDS)
        },
        "rows": int(valid.sum()),
        "clusters": int(len(np.unique(group_values[keep]))),
        "replicates": int(replicates),
        "seed": int(seed),
        "undefined_replicates": int((~np.isfinite(distribution)).sum()),
    }


def decide(primary: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered Overall and per-band non-regression rule."""
    overall = bool(primary["ci95"][1] < 0)
    worse = [band for band in BANDS if primary["band_ci95"][band][0] > 0]
    return {
        "passes": bool(overall and not worse),
        "overall_ci_upper_lt_zero": overall,
        "significantly_worse_bands": worse,
    }


def _score(mid: NDArray[Any], bands: NDArray[Any], mask: NDArray[np.bool_]) -> dict[str, Any]:
    values = np.asarray(mid, dtype=np.float64)
    band_values = np.asarray(bands, dtype=np.int64)
    keep = np.asarray(mask, dtype=bool)
    means: dict[str, float] = {}
    total = 0.0
    weight = 0.0
    for index, name in enumerate(BANDS):
        selected = values[keep & (band_values == index) & np.isfinite(values)]
        means[f"MiD{name}"] = float(selected.mean()) if len(selected) else float("nan")
        means[f"n_{name}"] = int(len(selected))
        if len(selected):
            total += BAND_WEIGHTS[name] * means[f"MiD{name}"]
            weight += BAND_WEIGHTS[name]
    return {
        "overall": float(total / weight) if weight else float("nan"),
        "rows": int((keep & np.isfinite(values) & (band_values >= 0)).sum()),
        **means,
    }


def build_results(
    truth: NDArray[Any],
    bands: NDArray[Any],
    groups: NDArray[Any],
    sat: NDArray[np.bool_],
    seed_predictions: dict[int, NDArray[Any]],
    *,
    replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    """Evaluate the fixed three-seed candidate and its pre-registered controls."""
    expected_seeds = (7, 13, 21)
    if tuple(sorted(seed_predictions)) != expected_seeds:
        raise ValueError(f"seed predictions must cover exactly {expected_seeds}")
    target = np.asarray(truth, dtype=np.float64)
    band_values = np.asarray(bands, dtype=np.int64)
    group_values = np.asarray(groups).astype(str)
    saturated = np.asarray(sat, dtype=bool)
    if not (target.shape == band_values.shape == group_values.shape == saturated.shape):
        raise ValueError("truth, bands, groups and sat must have identical shape")
    stacked = np.stack([np.asarray(seed_predictions[s], dtype=np.float64) for s in expected_seeds])
    if stacked.shape != (len(expected_seeds), len(target)):
        raise ValueError("each seed prediction must cover the complete population")
    candidate = mean_ttc(stacked)
    predictions = {f"S{s}": stacked[i] for i, s in enumerate(expected_seeds)} | {
        "MEAN_S7_S13_S21": candidate
    }
    mids = {name: row_mid(target, values) for name, values in predictions.items()}
    masks = {
        "ALL": np.ones(len(target), dtype=bool),
        "NOSAT": ~saturated,
        "SAT": saturated,
    }
    scores = {
        name: {population: _score(mid, band_values, mask) for population, mask in masks.items()}
        for name, mid in mids.items()
    }
    failure_masks = {name: failed(values) for name, values in predictions.items()}
    failures = {
        name: {
            population: {
                "count": int((failure_mask & mask).sum()),
                "rate": float((failure_mask & mask).sum() / mask.sum())
                if mask.any()
                else float("nan"),
            }
            for population, mask in masks.items()
        }
        for name, failure_mask in failure_masks.items()
    }
    contrasts: dict[str, dict[str, Any]] = {}
    for seed in expected_seeds:
        comparator = f"S{seed}"
        delta = mids["MEAN_S7_S13_S21"] - mids[comparator]
        contrasts[f"vs_{comparator}"] = {
            population: paired_sequence_bootstrap(
                delta,
                band_values,
                group_values,
                mask,
                replicates=replicates,
                seed=bootstrap_seed,
            )
            for population, mask in masks.items()
        }
    primary = contrasts["vs_S7"]["NOSAT"]
    decision = decide(primary) | {
        "population": "NOSAT",
        "candidate": "MEAN_S7_S13_S21",
        "comparator": "S7",
    }
    sequence_delta = mids["MEAN_S7_S13_S21"] - mids["S7"]
    per_sequence = {}
    for sequence in sorted(np.unique(group_values)):
        keep = masks["NOSAT"] & (group_values == sequence) & np.isfinite(sequence_delta)
        per_sequence[sequence] = float(sequence_delta[keep].mean()) if keep.any() else float("nan")
    decision["sequences_better"] = int(sum(value < 0 for value in per_sequence.values()))
    decision["sequences_total"] = int(sum(np.isfinite(value) for value in per_sequence.values()))
    return {
        "counts": {name: int(mask.sum()) for name, mask in masks.items()},
        "scores": scores,
        "failures": failures,
        "failed_row_indices": {
            name: np.flatnonzero(mask).astype(int).tolist() for name, mask in failure_masks.items()
        },
        "contrasts": contrasts,
        "decision": decision,
        "per_sequence_primary_delta_mean_mid": per_sequence,
        "candidate_ttc": candidate,
    }


__all__ = [
    "build_results",
    "decide",
    "mean_ttc",
    "paired_sequence_bootstrap",
    "stitch_oof",
]
