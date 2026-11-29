"""Cheap invariants for the compact RGB lane."""

import numpy as np
import torch

from operational.compact_rgb_outer.extract import luminance32
from operational.compact_rgb_outer.model import PhaseModel
from operational.compact_rgb_outer.train import fit_predict


def test_luminance_shape_and_t2_padding() -> None:
    value = luminance32(np.full((2, 3, 128, 128), 128, dtype=np.uint8))
    assert value.shape == (3, 32, 32) and not value[0].any() and np.all(value[1:] == 128)


def test_both_arms_are_finite() -> None:
    image = torch.zeros(2, 3, 32, 32, dtype=torch.uint8)
    geometry = torch.zeros(2, 10)
    assert torch.isfinite(PhaseModel(False)(image, geometry)).all()
    assert torch.isfinite(PhaseModel(True)(image, geometry)).all()


def test_real_training_smoke_cpu() -> None:
    generator = torch.Generator().manual_seed(20261129)
    images = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8, generator=generator)
    geometry = torch.randn(16, 10, generator=generator)
    target = torch.linspace(-1.0, 1.0, 16)
    config = {
        "seed": 20261129,
        "learning_rate": 0.0003,
        "weight_decay": 0.001,
        "huber_delta": 1.0,
        "batch_size": 4,
        "epochs": 1,
    }
    for rgb in (False, True):
        prediction, state = fit_predict(
            images,
            geometry,
            target,
            np.arange(12),
            np.arange(12, 16),
            rgb,
            config,
            torch.device("cpu"),
        )
        assert prediction.shape == (4,)
        assert np.isfinite(prediction).all()
        assert state
