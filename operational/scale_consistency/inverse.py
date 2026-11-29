"""Robust causal multi-lag inverse-scale TTC estimate and observable gate."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from operational.phase_geometry.geometry import slope_to_phase
from operational.phase_geometry.metrics import phase_to_ttc


@dataclass(frozen=True)
class InverseEstimate:
    """One query's inverse-fit estimate and target-free consistency diagnostics."""

    valid: bool
    phi: float
    ttc_seconds: float
    gate: float
    frames: int
    fit_residual: float
    lag_dispersion: float
    axis_dispersion: float
    direction_consistency: float


def _mad(values: NDArray[np.float64]) -> float:
    return float(np.median(np.abs(values - np.median(values)))) if len(values) else 0.0


def _irls(t: NDArray[np.float64], u: NDArray[np.float64]) -> tuple[float, float, float]:
    pair_slopes = [
        (u[j] - u[i]) / (t[j] - t[i])
        for i in range(len(t))
        for j in range(i + 1, len(t))
        if t[j] > t[i]
    ]
    beta = float(np.median(pair_slopes))
    alpha = float(np.median(u - beta * t))
    x = np.stack((np.ones(len(t)), t), axis=1)
    for _ in range(3):
        residual = u - (alpha + beta * t)
        scale = 1.4826 * _mad(residual) + 1e-12
        weight = np.minimum(1.0, 1.345 * scale / np.maximum(np.abs(residual), 1e-12))
        solution = np.linalg.lstsq(x * np.sqrt(weight[:, None]), u * np.sqrt(weight), rcond=None)[0]
        alpha, beta = map(float, solution)
    residual = u - (alpha + beta * t)
    normalized = _mad(residual) / max(float(np.median(np.abs(u))), 1e-12)
    return alpha, beta, normalized


def _quality_gate(
    support: float,
    direction: float,
    fit_residual: float,
    lag_dispersion: float,
    axis_dispersion: float,
) -> float:
    """Apply the frozen target-free gate after clipping every term to ``[0, 1]``."""

    support, direction, fit_residual, lag_dispersion, axis_dispersion = np.clip(
        [support, direction, fit_residual, lag_dispersion, axis_dispersion], 0.0, 1.0
    )
    return float(
        0.75
        * support
        * direction
        * math.exp(-fit_residual / 0.02 - lag_dispersion / 0.06 - axis_dispersion / 0.06)
    )


def estimate_inverse(
    times_s: NDArray[np.floating],
    boxes: NDArray[np.floating],
    *,
    query_s: float = 0.0,
) -> InverseEstimate:
    """Fit inverse width/height/area using only the 600 ms causal history."""

    time = np.asarray(times_s, dtype=np.float64).reshape(-1)
    box = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    keep = (time <= query_s) & (time >= query_s - 0.6)
    time, box = time[keep], box[keep]
    order = np.argsort(time, kind="stable")
    time, box = time[order] - query_s, box[order]
    width = box[:, 2] - box[:, 0] + 1.0
    height = box[:, 3] - box[:, 1] + 1.0
    valid_size = (width > 0) & (height > 0)
    time, box = time[valid_size], box[valid_size]
    width, height = width[valid_size], height[valid_size]
    frames = len(time)
    empty = InverseEstimate(False, 0.0, 60.0, 0.0, frames, math.inf, math.inf, math.inf, 0.0)
    if frames < 3 or time[-1] < -1e-9:
        return empty
    clipped = np.stack(
        (box[:, 0] <= 0, box[:, 2] >= 1279, box[:, 1] <= 0, box[:, 3] >= 719), axis=1
    )
    axes = (
        (width, ~(clipped[:, 0] | clipped[:, 1])),
        (height, ~(clipped[:, 2] | clipped[:, 3])),
        (np.sqrt(width * height), ~clipped.any(axis=1)),
    )
    phases: list[float] = []
    residuals: list[float] = []
    pair_phases: list[float] = []
    pair_signs: list[float] = []
    for size, free in axes:
        indexes = np.flatnonzero(free)
        span = time[indexes[-1]] - time[indexes[0]] if len(indexes) else 0.0
        if len(indexes) < 3 or indexes[-1] != frames - 1 or span < 0.2:
            continue
        t, s = time[indexes], size[indexes]
        _, beta, residual = _irls(t, 1.0 / s)
        k = -beta / (1.0 / s[-1])
        phases.append(float(slope_to_phase(k)))
        residuals.append(residual)
        for past in range(len(t) - 1):
            lag = -float(t[past])
            if 0.09 <= lag <= 0.65:
                pair_k = (1.0 - s[past] / s[-1]) / lag
                pair_phases.append(float(slope_to_phase(pair_k)))
                pair_signs.append(float(np.sign(pair_k)))
    if not phases or not pair_phases:
        return empty
    phase_values = np.asarray(phases, dtype=np.float64)
    pair_values = np.asarray(pair_phases, dtype=np.float64)
    phi = float(np.median(phase_values))
    signs = np.asarray(pair_signs)
    median_sign = np.sign(np.median(signs))
    direction = float(np.mean(signs == median_sign))
    fit_resid = float(np.median(residuals))
    lag_disp = _mad(pair_values)
    axis_disp = _mad(phase_values)
    support = min(1.0, (frames - 2) / 3.0)
    gate = _quality_gate(support, direction, fit_resid, lag_disp, axis_disp)
    return InverseEstimate(
        True,
        phi,
        float(phase_to_ttc(np.asarray([phi]))[0]),
        gate,
        frames,
        fit_resid,
        lag_disp,
        axis_disp,
        direction,
    )


__all__ = ["InverseEstimate", "estimate_inverse"]
