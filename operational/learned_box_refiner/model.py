"""Fixed low-cost event-raster coordinate refiner."""

from __future__ import annotations

import math
from collections.abc import Sequence

import cv2
import numpy as np
import torch
from torch import nn

NATIVE_WIDTH = 1280.0
NATIVE_HEIGHT = 720.0
RASTER_SCALE = 4.0
GRID = 4
EXPANSION = 0.25
CENTER_BOUND = 0.25
LOG_SCALE_BOUND = 0.35
FEATURES = 69


class BoxRefiner(nn.Module):
    """Predict bounded centre/scale residuals from a box-aligned event crop."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(FEATURES, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 4),
            nn.Tanh(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        bounded = torch.tensor(
            [CENTER_BOUND, CENTER_BOUND, LOG_SCALE_BOUND, LOG_SCALE_BOUND],
            dtype=features.dtype,
            device=features.device,
        )
        return self.network(features) * bounded


def _moments(crop: np.ndarray) -> tuple[float, float]:
    if crop.size == 0:
        return 0.0, 0.0
    values = np.log1p(crop.astype(np.float32)) / math.log(256.0)
    return float(values.mean()), float(values.std())


def features_for_box(raster: np.ndarray, row: Sequence[float]) -> np.ndarray:
    """Return the preregistered 69 features for one proposal."""
    if raster.shape != (2, 180, 320):
        raise ValueError(f"expected raster (2,180,320), got {raster.shape}")
    x0, y0, x1, y1, score = map(float, row[:5])
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        raise ValueError("proposal box must be nondegenerate")
    rx0 = (x0 - EXPANSION * width) / RASTER_SCALE
    ry0 = (y0 - EXPANSION * height) / RASTER_SCALE
    rx1 = (x1 + EXPANSION * width) / RASTER_SCALE
    ry1 = (y1 + EXPANSION * height) / RASTER_SCALE
    result: list[float] = []
    left = int(np.clip(np.floor(rx0), 0, 320))
    top = int(np.clip(np.floor(ry0), 0, 180))
    right = int(np.clip(np.ceil(rx1), 0, 320))
    bottom = int(np.clip(np.ceil(ry1), 0, 180))
    for polarity in range(2):
        crop = np.log1p(raster[polarity, top:bottom, left:right].astype(np.float32))
        crop /= math.log(256.0)
        if crop.size:
            means = cv2.resize(crop, (GRID, GRID), interpolation=cv2.INTER_AREA)
            seconds = cv2.resize(np.square(crop), (GRID, GRID), interpolation=cv2.INTER_AREA)
            stds = np.sqrt(np.maximum(0.0, seconds - np.square(means)))
        else:
            means = stds = np.zeros((GRID, GRID), np.float32)
        for mean, std in zip(means.flat, stds.flat, strict=True):
            result.extend((float(mean), float(std)))
    result.extend(
        [
            (x0 + x1) / (2 * NATIVE_WIDTH),
            (y0 + y1) / (2 * NATIVE_HEIGHT),
            math.log(width / NATIVE_WIDTH),
            math.log(height / NATIVE_HEIGHT),
            0.0,
        ]
    )
    values = np.asarray(result, dtype=np.float32)
    if values.shape != (FEATURES,) or not np.isfinite(values).all():
        raise ValueError("nonfinite or malformed refiner feature")
    return values


def encode_target(row: Sequence[float], target: Sequence[float]) -> np.ndarray:
    """Encode a ground-truth box relative to a proposal."""
    x0, y0, x1, y1 = map(float, row[:4])
    gx0, gy0, gx1, gy1 = map(float, target[:4])
    width, height = x1 - x0, y1 - y0
    result = np.asarray(
        [
            ((gx0 + gx1) - (x0 + x1)) / (2 * width),
            ((gy0 + gy1) - (y0 + y1)) / (2 * height),
            math.log(max(1.0, gx1 - gx0) / width),
            math.log(max(1.0, gy1 - gy0) / height),
        ],
        dtype=np.float32,
    )
    bounds = np.asarray([CENTER_BOUND, CENTER_BOUND, LOG_SCALE_BOUND, LOG_SCALE_BOUND], np.float32)
    return np.clip(result, -bounds, bounds)


def apply_residual(
    row: Sequence[float], residual: Sequence[float], multiplier: float = 1.0
) -> list[float]:
    """Apply a bounded residual while preserving the proposal score."""
    x0, y0, x1, y1, score = map(float, row[:5])
    width, height = x1 - x0, y1 - y0
    dx, dy, dw, dh = (float(value) * multiplier for value in residual)
    cx = (x0 + x1) * 0.5 + dx * width
    cy = (y0 + y1) * 0.5 + dy * height
    new_width = width * math.exp(dw)
    new_height = height * math.exp(dh)
    box = np.asarray(
        [
            cx - new_width * 0.5,
            cy - new_height * 0.5,
            cx + new_width * 0.5,
            cy + new_height * 0.5,
        ],
        dtype=np.float64,
    )
    box[[0, 2]] = np.clip(box[[0, 2]], 0.0, NATIVE_WIDTH - 1)
    box[[1, 3]] = np.clip(box[[1, 3]], 0.0, NATIVE_HEIGHT - 1)
    if box[2] <= box[0] or box[3] <= box[1]:
        return [x0, y0, x1, y1, score]
    return [*box.tolist(), score]
