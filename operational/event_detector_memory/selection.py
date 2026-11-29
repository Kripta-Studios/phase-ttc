"""Frozen proposal-selection and analytic event correction for memory arms."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from e_jepa_ttc.detection.causal_tracker import box_iou
from operational.event_detector_aug.evaluate import _proposal_arms

MAX_PROPOSALS = 32
MEMORY_SCORE_DECAY = 0.95
CROSS_SOURCE_IOU = 0.6
SEARCH_EXPANSION = 0.25
MAX_CENTER_SHIFT = 0.25
MIN_SCALE = 0.75
MAX_SCALE = 1.25
CORRECTION_BLEND = 0.5
NATIVE_WIDTH = 1280.0
NATIVE_HEIGHT = 720.0
RASTER_SCALE = 4.0


def dual_rows(
    frozen: Sequence[Sequence[float]], candidate: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Return the deployed top-16 plus up-to-16 nonredundant dual arm."""
    def valid(rows: Sequence[Sequence[float]]) -> list[list[float]]:
        return [
            list(map(float, row))
            for row in rows
            if len(row) == 5
            and all(np.isfinite(float(value)) for value in row)
            and float(row[2]) > float(row[0])
            and float(row[3]) > float(row[1])
            and 0 <= float(row[4]) <= 1
        ]

    return _proposal_arms([], valid(frozen), valid(candidate))["combined_event_ceiling"]


def memory_rows(previous_dual: Sequence[Sequence[float]]) -> list[list[float]]:
    """Create the one-tick memory candidates with the preregistered score decay."""
    return [
        [*map(float, row[:4]), float(row[4]) * MEMORY_SCORE_DECAY]
        for row in previous_dual[:MAX_PROPOSALS]
    ]


def compete(
    current: Sequence[Sequence[float]], memory: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Let current and one-tick memory boxes compete under one 32-box budget."""
    pool = [
        (float(row[4]), 0, index, [*map(float, row[:5])])
        for index, row in enumerate(current)
    ] + [
        (float(row[4]), 1, index, [*map(float, row[:5])])
        for index, row in enumerate(memory)
    ]
    pool.sort(key=lambda item: (-item[0], item[1], item[2]))
    selected: list[tuple[int, list[float]]] = []
    for _, source, _, row in pool:
        if len(selected) == MAX_PROPOSALS:
            break
        if any(
            old_source != source
            and box_iou(tuple(row[:4]), tuple(old[:4])) >= CROSS_SOURCE_IOU
            for old_source, old in selected
        ):
            continue
        selected.append((source, row))
    return [row for _, row in selected]


def _weighted_quantile(weights: np.ndarray, quantile: float) -> float:
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("weighted quantile requires positive activity")
    cumulative = np.cumsum(weights, dtype=np.float64)
    return float(np.searchsorted(cumulative, quantile * total, side="left"))


def correct_box(row: Sequence[float], raster: np.ndarray) -> list[float]:
    """Correct one previous box from current causal raster activity only."""
    if raster.shape != (2, 180, 320):
        raise ValueError(f"expected raster shape (2, 180, 320), got {raster.shape}")
    x0, y0, x1, y1, score = map(float, row[:5])
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        raise ValueError("memory box must be nondegenerate")
    rx0, ry0, rx1, ry1 = (value / RASTER_SCALE for value in (x0, y0, x1, y1))
    rw, rh = rx1 - rx0, ry1 - ry0
    left = max(0, int(np.floor(rx0 - SEARCH_EXPANSION * rw)))
    top = max(0, int(np.floor(ry0 - SEARCH_EXPANSION * rh)))
    right = min(320, int(np.ceil(rx1 + SEARCH_EXPANSION * rw)))
    bottom = min(180, int(np.ceil(ry1 + SEARCH_EXPANSION * rh)))
    activity = raster[:, top:bottom, left:right].astype(np.float64).sum(axis=0)
    if activity.size == 0 or float(activity.sum()) <= 0:
        return [x0, y0, x1, y1, score]
    x_weights, y_weights = activity.sum(axis=0), activity.sum(axis=1)
    qx10 = left + _weighted_quantile(x_weights, 0.10)
    qx50 = left + _weighted_quantile(x_weights, 0.50)
    qx90 = left + _weighted_quantile(x_weights, 0.90)
    qy10 = top + _weighted_quantile(y_weights, 0.10)
    qy50 = top + _weighted_quantile(y_weights, 0.50)
    qy90 = top + _weighted_quantile(y_weights, 0.90)

    previous_cx, previous_cy = (rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5
    target_cx = float(
        np.clip(
            qx50,
            previous_cx - MAX_CENTER_SHIFT * rw,
            previous_cx + MAX_CENTER_SHIFT * rw,
        )
    )
    target_cy = float(
        np.clip(
            qy50,
            previous_cy - MAX_CENTER_SHIFT * rh,
            previous_cy + MAX_CENTER_SHIFT * rh,
        )
    )
    target_w = float(np.clip(max(1.0, qx90 - qx10), MIN_SCALE * rw, MAX_SCALE * rw))
    target_h = float(np.clip(max(1.0, qy90 - qy10), MIN_SCALE * rh, MAX_SCALE * rh))
    cx = (1 - CORRECTION_BLEND) * previous_cx + CORRECTION_BLEND * target_cx
    cy = (1 - CORRECTION_BLEND) * previous_cy + CORRECTION_BLEND * target_cy
    corrected_w = (1 - CORRECTION_BLEND) * rw + CORRECTION_BLEND * target_w
    corrected_h = (1 - CORRECTION_BLEND) * rh + CORRECTION_BLEND * target_h
    native = np.asarray(
        [
            (cx - corrected_w * 0.5) * RASTER_SCALE,
            (cy - corrected_h * 0.5) * RASTER_SCALE,
            (cx + corrected_w * 0.5) * RASTER_SCALE,
            (cy + corrected_h * 0.5) * RASTER_SCALE,
        ],
        dtype=np.float64,
    )
    native[[0, 2]] = np.clip(native[[0, 2]], 0.0, NATIVE_WIDTH)
    native[[1, 3]] = np.clip(native[[1, 3]], 0.0, NATIVE_HEIGHT)
    if native[2] <= native[0] or native[3] <= native[1]:
        return [x0, y0, x1, y1, score]
    return [*native.tolist(), score]


def corrected_memory_rows(
    previous_dual: Sequence[Sequence[float]], raster: np.ndarray
) -> list[list[float]]:
    """Correct exactly the candidates offered to the uncorrected carry arm."""
    return [correct_box(row, raster) for row in memory_rows(previous_dual)]


def proposal_arms(
    frozen: Sequence[Sequence[float]],
    candidate: Sequence[Sequence[float]],
    previous_dual: Sequence[Sequence[float]],
    raster: np.ndarray,
) -> dict[str, list[list[float]]]:
    """Build all three frozen arms for one tick."""
    current = dual_rows(frozen, candidate)
    carry = memory_rows(previous_dual)
    corrected = corrected_memory_rows(previous_dual, raster)
    return {
        "dual_16_16": current,
        "carry_previous": compete(current, carry),
        "event_corrected_previous": compete(current, corrected),
    }
