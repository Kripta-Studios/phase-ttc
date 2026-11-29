from __future__ import annotations

import numpy as np
import torch

from operational.learned_box_refiner.model import (
    BoxRefiner,
    apply_residual,
    features_for_box,
)


def test_refiner_features_are_finite_and_score_free() -> None:
    raster = np.zeros((2, 180, 320), dtype=np.uint8)
    raster[:, 40:80, 50:100] = 12
    first = features_for_box(raster, [180, 140, 420, 360, 0.1])
    second = features_for_box(raster, [180, 140, 420, 360, 0.9])
    assert first.shape == (69,)
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)
    assert first[-1] == 0.0


def test_zero_residual_preserves_box_and_score() -> None:
    row = [100.0, 80.0, 300.0, 220.0, 0.73]
    assert apply_residual(row, [0.0, 0.0, 0.0, 0.0]) == row


def test_model_output_is_bounded() -> None:
    model = BoxRefiner()
    output = model(torch.randn(20, 69))
    assert output.shape == (20, 4)
    assert torch.all(output[:, :2].abs() <= 0.25)
    assert torch.all(output[:, 2:].abs() <= 0.35)
