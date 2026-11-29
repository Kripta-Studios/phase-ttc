"""Focused tests for the single-seed S7 agreement evaluator."""

from __future__ import annotations

import numpy as np

from operational.agreement_blend.s7.evaluate import _pooled_distribution


def test_pooled_distribution_resamples_whole_sequences() -> None:
    values = np.asarray([1.0, 3.0, 10.0])
    groups = np.asarray(["a", "a", "b"])
    draws = np.asarray([[0, 0], [1, 1], [0, 1]], dtype=np.int64)
    actual = _pooled_distribution(values, groups, draws)
    np.testing.assert_allclose(actual, [2.0, 10.0, 14.0 / 3.0])

