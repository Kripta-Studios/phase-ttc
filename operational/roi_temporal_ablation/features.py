"""Pure within-ROI temporal-expansion features."""

from __future__ import annotations

import hashlib

import numpy as np
from numpy.typing import NDArray

MIN_HALF = 16
EPS = 1e-4


def permutation_seed(sample_token: str) -> int:
    """Stable PCG64 seed bound to one query identity."""
    payload = f"roi-temporal-permute-v1\0{sample_token}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _scale(x: NDArray[np.float64], y: NDArray[np.float64], width: float, height: float) -> float:
    cx, cy = float(np.median(x)), float(np.median(y))
    radius2 = ((x - cx) / width) ** 2 + ((y - cy) / height) ** 2
    return float(np.sqrt(np.mean(radius2)))


def expansion_feature(
    x: NDArray[np.generic],
    y: NDArray[np.generic],
    t: NDArray[np.generic],
    box: NDArray[np.generic],
    *,
    sample_token: str,
    permuted: bool,
) -> NDArray[np.float32]:
    """Return normalized expansion and validity for events inside a fixed causal ROI."""
    xx = np.asarray(x, dtype=np.float64).reshape(-1)
    yy = np.asarray(y, dtype=np.float64).reshape(-1)
    tt = np.asarray(t, dtype=np.int64).reshape(-1)
    if not (xx.shape == yy.shape == tt.shape):
        raise ValueError("event arrays are misaligned")
    b = np.asarray(box, dtype=np.float64).reshape(4)
    x1, y1, x2, y2 = b
    width, height = max(float(x2 - x1), 1.0), max(float(y2 - y1), 1.0)
    inside = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
    xx, yy, tt = xx[inside], yy[inside], tt[inside]
    if permuted and len(tt):
        tt = tt[np.random.default_rng(permutation_seed(sample_token)).permutation(len(tt))]
    if len(tt) < 2 * MIN_HALF:
        return np.zeros(2, dtype=np.float32)
    midpoint = int((int(tt.min()) + int(tt.max()) + 1) // 2)
    early, late = tt < midpoint, tt >= midpoint
    if int(early.sum()) < MIN_HALF or int(late.sum()) < MIN_HALF:
        return np.zeros(2, dtype=np.float32)
    early_time, late_time = float(tt[early].mean()), float(tt[late].mean())
    delta_s = (late_time - early_time) * 1e-6
    if delta_s <= 0:
        return np.zeros(2, dtype=np.float32)
    first = _scale(xx[early], yy[early], width, height)
    second = _scale(xx[late], yy[late], width, height)
    expansion = np.clip((np.log(second + EPS) - np.log(first + EPS)) / delta_s, -20, 20) / 20
    return np.asarray([expansion, 1.0], dtype=np.float32)


__all__ = ["MIN_HALF", "expansion_feature", "permutation_seed"]
