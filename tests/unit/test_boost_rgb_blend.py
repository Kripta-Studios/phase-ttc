import numpy as np

from operational.boost_rgb_blend.evaluate import (
    _band_distribution,
    _distribution,
    _mean_distribution,
)
from operational.phase_geometry import metrics


def test_sequence_bootstrap_distributions_are_paired_and_finite() -> None:
    truth = np.array([1.0, 4.0, 8.0, -2.0, 2.0, 5.0, 9.0, -3.0])
    prediction = truth + 0.1
    groups = np.array(["a"] * 4 + ["b"] * 4)
    draws = np.array([[0, 1], [1, 1], [0, 0]])
    assert np.isfinite(_distribution(truth, prediction, groups, draws)).all()
    assert np.isfinite(_band_distribution(truth, prediction, groups, draws, 0)).all()
    mean_draws = _mean_distribution(prediction - truth, groups, draws)
    np.testing.assert_allclose(mean_draws, 0.1)


def test_fixed_blend_is_exact_convex_phase_combination() -> None:
    rgb = np.array([-4.0, 2.0, 8.0])
    # Use valid same-domain values: convex phase blending cannot cross the TTC singularity.
    boost = np.array([-2.0, 6.0, 4.0])
    phase = 0.75 * metrics.ttc_to_phase(rgb) + 0.25 * metrics.ttc_to_phase(boost)
    blended = metrics.phase_to_ttc(phase)
    np.testing.assert_allclose(metrics.ttc_to_phase(blended), phase)
    assert ((blended < 0) | (blended > 0.1)).all()
