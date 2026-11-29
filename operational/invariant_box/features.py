"""Causal center and aspect features computed from observed (possibly clipped) boxes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from operational.phase_geometry.geometry import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    WINDOW_US,
    build_track_pool,
)

INVARIANT_FIELDS = (
    "center_x_current_normalized",
    "center_y_current_normalized",
    "center_x_change_normalized",
    "center_y_change_normalized",
    "center_x_velocity_normalized_per_second",
    "center_y_velocity_normalized_per_second",
    "log_aspect_current",
    "log_aspect_change",
    "log_aspect_velocity_per_second",
)


def _slope(seconds: NDArray[np.float64], values: NDArray[np.float64]) -> float:
    centered = seconds - seconds.mean()
    denominator = float(np.dot(centered, centered))
    if denominator <= 0.0:
        return 0.0
    return float(np.dot(centered, values - values.mean()) / denominator)


def window_invariant_features(
    frame_us: Sequence[int] | NDArray[Any],
    boxes: Sequence[Sequence[float]] | NDArray[Any],
    query_us: int,
    *,
    window_us: int = WINDOW_US,
    maximum_frames: int = 7,
) -> NDArray[np.float32]:
    """Return nine causal cues from the same last seven observations in the geometry window."""
    times = np.asarray(frame_us, dtype=np.int64).reshape(-1)
    observed = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(times) != len(observed):
        raise ValueError("frame times and boxes are misaligned")
    keep = (times <= query_us) & (times >= query_us - window_us)
    times, observed = times[keep], observed[keep]
    order = np.argsort(times, kind="stable")
    times, observed = times[order], observed[order]
    widths = observed[:, 2] - observed[:, 0] + 1.0
    heights = observed[:, 3] - observed[:, 1] + 1.0
    valid = (widths > 0.0) & (heights > 0.0)
    times, observed, widths, heights = (
        times[valid],
        observed[valid],
        widths[valid],
        heights[valid],
    )
    if len(times) > maximum_frames:
        times, observed, widths, heights = (
            times[-maximum_frames:],
            observed[-maximum_frames:],
            widths[-maximum_frames:],
            heights[-maximum_frames:],
        )
    if not len(times):
        return np.zeros(len(INVARIANT_FIELDS), dtype=np.float32)
    center_x = 0.5 * (observed[:, 0] + observed[:, 2])
    center_y = 0.5 * (observed[:, 1] + observed[:, 3])
    log_aspect = np.log(widths / heights)
    delta_x = float(center_x[-1] - center_x[0]) if len(times) >= 2 else 0.0
    delta_y = float(center_y[-1] - center_y[0]) if len(times) >= 2 else 0.0
    delta_aspect = float(log_aspect[-1] - log_aspect[0]) if len(times) >= 2 else 0.0
    seconds = (times - int(query_us)).astype(np.float64) * 1e-6
    values = np.asarray(
        [
            center_x[-1] / IMAGE_WIDTH,
            center_y[-1] / IMAGE_HEIGHT,
            delta_x / IMAGE_WIDTH,
            delta_y / IMAGE_HEIGHT,
            _slope(seconds, center_x) / IMAGE_WIDTH if len(times) >= 2 else 0.0,
            _slope(seconds, center_y) / IMAGE_HEIGHT if len(times) >= 2 else 0.0,
            log_aspect[-1],
            delta_aspect,
            _slope(seconds, log_aspect) if len(times) >= 2 else 0.0,
        ],
        dtype=np.float64,
    )
    if not np.isfinite(values).all():
        raise ValueError("invariant feature vector is non-finite")
    return values.astype(np.float32)


def compute_invariant_table(
    sequence_id: Sequence[str],
    track_id: Sequence[str],
    timestamp_us: Sequence[int] | NDArray[Any],
    frame_us: Sequence[Sequence[int]],
    boxes: Sequence[Sequence[Sequence[float]]],
) -> tuple[NDArray[np.float32], int]:
    """Compute aligned causal features while respecting first availability of each frame."""
    row_times = np.asarray(timestamp_us, dtype=np.int64)
    keys = [f"{s}\x00{t}" for s, t in zip(sequence_id, track_id, strict=True)]
    groups: dict[str, list[int]] = {}
    for index, key in enumerate(keys):
        groups.setdefault(key, []).append(index)
    table = np.zeros((len(row_times), len(INVARIANT_FIELDS)), dtype=np.float32)
    disagreements = 0
    for members in groups.values():
        pool = build_track_pool(
            row_times[members], [frame_us[i] for i in members], [boxes[i] for i in members]
        )
        disagreements += pool.disagreements
        for index in members:
            available = pool.available_us <= row_times[index]
            table[index] = window_invariant_features(
                pool.frame_us[available], pool.boxes[available], int(row_times[index])
            )
    return table, disagreements


__all__ = ["INVARIANT_FIELDS", "compute_invariant_table", "window_invariant_features"]
