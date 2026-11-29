"""Grouped folds and family-wise paired sequence bootstrap."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from operational.phase_geometry.metrics import WEIGHT_VECTOR


def assigned_folds(sequence_ids: Sequence[str], *, seed: int, folds: int = 5) -> dict[str, int]:
    """Balanced deterministic fold assignment using identity hashes only."""

    unique = sorted(set(map(str, sequence_ids)))
    ranked = sorted(
        unique,
        key=lambda value: hashlib.sha256(
            f"PHASE_SCALE_CONSISTENCY_V1:{seed}:{value}".encode()
        ).digest(),
    )
    return {sequence: index % folds for index, sequence in enumerate(ranked)}


def _overall(values: NDArray[np.float64], bands: NDArray[np.int64]) -> float:
    means = np.asarray([
        np.mean(values[bands == index]) if np.any(bands == index) else np.nan
        for index in range(4)
    ])
    present = np.isfinite(means)
    return float(np.sum(means[present] * WEIGHT_VECTOR[present]) / WEIGHT_VECTOR[present].sum())


def simultaneous_bootstrap(
    differences: Mapping[str, NDArray[Any]],
    bands: NDArray[Any],
    groups: NDArray[Any],
    *,
    seed: int,
    replicates: int = 20_000,
) -> dict[str, Any]:
    """Bootstrap whole sequences and apply the fixed four-way Bonferroni upper bound."""

    if len(differences) != 4:
        raise ValueError("exactly four preregistered contrasts are required")
    names, inverse = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    band = np.asarray(bands, dtype=np.int64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(names), size=(replicates, len(names)))
    result: dict[str, Any] = {}
    for label, raw in differences.items():
        values = np.asarray(raw, dtype=np.float64)
        if len(values) != len(band) or not np.isfinite(values).all():
            raise ValueError(f"{label}: nonfinite or misaligned differences")
        point = _overall(values, band)
        sums = np.zeros((len(names), 4), dtype=np.float64)
        counts = np.zeros((len(names), 4), dtype=np.float64)
        eligible = (band >= 0) & (band < 4)
        np.add.at(sums, (inverse[eligible], band[eligible]), values[eligible])
        np.add.at(counts, (inverse[eligible], band[eligible]), 1.0)
        sampled_sums = sums[draws].sum(axis=1)
        sampled_counts = counts[draws].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            means = sampled_sums / sampled_counts
        present = sampled_counts > 0
        weights = present * WEIGHT_VECTOR
        distribution = np.sum(np.where(present, means, 0.0) * WEIGHT_VECTOR, axis=1) / np.sum(
            weights, axis=1
        )
        result[label] = {
            "point": point,
            "upper_one_sided_98_75": float(np.quantile(distribution, 0.9875)),
            "central_97_5": [
                float(np.quantile(distribution, 0.0125)),
                float(np.quantile(distribution, 0.9875)),
            ],
        }
    return {
        "contrasts": result,
        "passed": bool(all(value["upper_one_sided_98_75"] < 0 for value in result.values())),
        "replicates": replicates,
        "seed": seed,
        "clusters": len(names),
        "familywise_alpha": 0.05,
        "per_contrast_alpha": 0.0125,
    }


__all__ = ["assigned_folds", "simultaneous_bootstrap"]
