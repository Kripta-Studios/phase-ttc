"""Deterministic causal perturbations of complete box histories."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720


def stable_normal(seed: int, sequence_id: str, track_id: str, frame_us: int) -> float:
    """Return a stable standard-normal draw for one physical track frame."""
    payload = f"{seed}\0{sequence_id}\0{track_id}\0{int(frame_us)}".encode()
    raw = hashlib.sha256(payload).digest()
    # Two open-interval uniforms, independent of Python/NumPy RNG implementation details.
    u1 = (int.from_bytes(raw[:8], "big") + 0.5) / 2**64
    u2 = (int.from_bytes(raw[8:16], "big") + 0.5) / 2**64
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def frame_scale(
    family: str,
    level: float,
    *,
    seed: int,
    sequence_id: str,
    track_id: str,
    frame_us: int,
) -> float:
    """Scale for a track/frame; lognormal noise has mean one and requested CV."""
    if family == "constant_track":
        if level <= 0:
            raise ValueError("constant scale must be positive")
        return float(level)
    if family != "independent_frame":
        raise ValueError(f"unknown perturbation family: {family}")
    if level < 0:
        raise ValueError("noise sigma must be nonnegative")
    if level == 0:
        return 1.0
    log_sigma = math.sqrt(math.log1p(level * level))
    log_mean = -0.5 * log_sigma * log_sigma
    z = stable_normal(seed, sequence_id, track_id, frame_us)
    return math.exp(log_mean + log_sigma * z)


def scale_box(box: Sequence[float] | NDArray[Any], factor: float) -> NDArray[np.float64]:
    """Scale one inclusive xyxy box about its center and clip it to the image."""
    b = np.asarray(box, dtype=np.float64)
    if b.shape != (4,) or factor <= 0 or not np.isfinite(b).all():
        raise ValueError("box must be finite xyxy and factor must be positive")
    cx = 0.5 * (b[0] + b[2])
    cy = 0.5 * (b[1] + b[3])
    half_w = 0.5 * (b[2] - b[0] + 1.0) * factor
    half_h = 0.5 * (b[3] - b[1] + 1.0) * factor
    out = np.asarray(
        [cx - half_w + 0.5, cy - half_h + 0.5, cx + half_w - 0.5, cy + half_h - 0.5]
    )
    out[[0, 2]] = np.clip(out[[0, 2]], 0.0, IMAGE_WIDTH - 1.0)
    out[[1, 3]] = np.clip(out[[1, 3]], 0.0, IMAGE_HEIGHT - 1.0)
    if out[2] < out[0] or out[3] < out[1]:
        raise ValueError("perturbation produced an invalid box")
    return out


def perturb_histories(
    sequence_ids: Sequence[str],
    track_ids: Sequence[str],
    frame_times: Sequence[Sequence[int] | NDArray[Any]],
    box_histories: Sequence[Sequence[Sequence[float]] | NDArray[Any]],
    *,
    family: str,
    level: float,
    seed: int,
) -> list[NDArray[np.float64]]:
    """Perturb histories while assigning repeated physical frames identical boxes."""
    cache: dict[tuple[str, str, int], NDArray[np.float64]] = {}
    original: dict[tuple[str, str, int], NDArray[np.float64]] = {}
    output: list[NDArray[np.float64]] = []
    for seq, track, times, boxes in zip(
        sequence_ids, track_ids, frame_times, box_histories, strict=True
    ):
        row: list[NDArray[np.float64]] = []
        for timestamp, box in zip(times, boxes, strict=True):
            key = (str(seq), str(track), int(timestamp))
            source = np.asarray(box, dtype=np.float64)
            if key in original and not np.array_equal(source, original[key]):
                raise ValueError(f"conflicting source box for {key}")
            original.setdefault(key, source.copy())
            if key not in cache:
                factor = frame_scale(
                    family,
                    level,
                    seed=seed,
                    sequence_id=key[0],
                    track_id=key[1],
                    frame_us=key[2],
                )
                cache[key] = scale_box(source, factor)
            row.append(cache[key])
        output.append(np.asarray(row, dtype=np.float64).reshape(-1, 4))
    return output


def box_iou(a: NDArray[Any], b: NDArray[Any]) -> NDArray[np.float64]:
    """Inclusive-coordinate IoU for aligned ``[N,4]`` arrays."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    left = np.maximum(x[:, :2], y[:, :2])
    right = np.minimum(x[:, 2:], y[:, 2:])
    wh = np.maximum(right - left + 1.0, 0.0)
    intersection = wh[:, 0] * wh[:, 1]
    area_x = (x[:, 2] - x[:, 0] + 1.0) * (x[:, 3] - x[:, 1] + 1.0)
    area_y = (y[:, 2] - y[:, 0] + 1.0) * (y[:, 3] - y[:, 1] + 1.0)
    return intersection / (area_x + area_y - intersection)


__all__ = [
    "box_iou",
    "frame_scale",
    "perturb_histories",
    "scale_box",
    "stable_normal",
]
