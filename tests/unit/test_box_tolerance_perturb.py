from __future__ import annotations

import numpy as np

from operational.box_tolerance.perturb import frame_scale, perturb_histories, scale_box
from operational.box_tolerance.run import validate_histories


def test_noise_is_deterministic_and_varies_by_frame() -> None:
    values = [
        frame_scale("independent_frame", 0.1, seed=17, sequence_id="s", track_id="t", frame_us=t)
        for t in (1, 2, 3)
    ]
    again = [
        frame_scale("independent_frame", 0.1, seed=17, sequence_id="s", track_id="t", frame_us=t)
        for t in (1, 2, 3)
    ]
    assert values == again
    assert len(set(values)) == 3


def test_repeated_physical_frame_gets_identical_perturbation() -> None:
    histories = perturb_histories(
        ["s", "s"],
        ["t", "t"],
        [[100], [100, 200]],
        [[[10, 20, 30, 40]], [[10, 20, 30, 40], [11, 21, 31, 41]]],
        family="independent_frame",
        level=0.2,
        seed=9,
    )
    np.testing.assert_array_equal(histories[0][0], histories[1][0])


def test_future_frame_does_not_change_past_box() -> None:
    short = perturb_histories(
        ["s"],
        ["t"],
        [[100]],
        [[[10, 20, 30, 40]]],
        family="independent_frame",
        level=0.2,
        seed=9,
    )
    long = perturb_histories(
        ["s"],
        ["t"],
        [[100, 200]],
        [[[10, 20, 30, 40], [11, 21, 31, 41]]],
        family="independent_frame",
        level=0.2,
        seed=9,
    )
    np.testing.assert_array_equal(short[0][0], long[0][0])


def test_scale_box_identity_and_sensor_clipping() -> None:
    np.testing.assert_allclose(scale_box([10, 20, 30, 40], 1.0), [10, 20, 30, 40])
    expanded = scale_box([0, 0, 1279, 719], 3.0)
    np.testing.assert_array_equal(expanded, [0, 0, 1279, 719])


def test_history_guard_rejects_empty_nonmonotonic_and_future_frames() -> None:
    with np.testing.assert_raises_regex(ValueError, "empty"):
        validate_histories(np.asarray([10]), [np.asarray([])], [np.empty((0, 4))])
    with np.testing.assert_raises_regex(ValueError, "non-monotonic"):
        validate_histories(
            np.asarray([10]),
            [np.asarray([2, 1])],
            [np.asarray([[0, 0, 1, 1], [0, 0, 1, 1]])],
        )
    with np.testing.assert_raises_regex(ValueError, "later than"):
        validate_histories(
            np.asarray([10]),
            [np.asarray([2, 11])],
            [np.asarray([[0, 0, 1, 1], [0, 0, 1, 1]])],
        )
