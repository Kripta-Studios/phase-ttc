from __future__ import annotations

import numpy as np

from operational.box_tolerance.perturb import scale_box
from operational.invariant_box.factorial_followup import paired_mae_ci
from operational.invariant_box.features import INVARIANT_FIELDS, window_invariant_features


def test_invariant_features_ignore_unclipped_isotropic_scale() -> None:
    times = np.arange(7, dtype=np.int64) * 100_000
    boxes = np.asarray([[400 + i, 200 + 2 * i, 500 + i, 300 + 2 * i] for i in range(7)])
    scaled = np.asarray([scale_box(box, 0.8 + 0.05 * i) for i, box in enumerate(boxes)])
    clean = window_invariant_features(times, boxes, int(times[-1]))
    changed = window_invariant_features(times, scaled, int(times[-1]))
    np.testing.assert_allclose(clean, changed, atol=1e-6)
    assert clean.shape == (len(INVARIANT_FIELDS),)


def test_invariant_features_use_actual_clipped_boxes() -> None:
    times = np.asarray([0, 100_000], dtype=np.int64)
    boxes = np.asarray([[0, 100, 99, 199], [0, 100, 109, 199]], dtype=np.float64)
    scaled = np.asarray([scale_box(box, 1.5) for box in boxes])
    clean = window_invariant_features(times, boxes, 100_000)
    changed = window_invariant_features(times, scaled, 100_000)
    assert not np.allclose(clean, changed)


def test_invariant_features_are_causal_and_limit_to_seven_frames() -> None:
    times = np.arange(10, dtype=np.int64) * 100_000
    boxes = np.asarray([[100 + i, 100, 200 + i, 200] for i in range(10)])
    base = window_invariant_features(times, boxes, 800_000)
    boxes[9] = [0, 0, 1279, 719]
    future_changed = window_invariant_features(times, boxes, 800_000)
    np.testing.assert_array_equal(base, future_changed)


def test_paired_mae_ci_reports_candidate_minus_control() -> None:
    truth = np.asarray([1.0, 2.0, 3.0, 4.0])
    control = np.asarray([2.0, 3.0, 4.0, 5.0])
    candidate = truth.copy()
    result = paired_mae_ci(truth, candidate, control, np.asarray(["a", "a", "b", "b"]))
    assert result["point"] == -1.0
    assert result["ci95_high"] == -1.0
