from __future__ import annotations

import numpy as np

from operational.box_tolerance.followup import causal_log_size_ema


def test_ema_is_causal_and_repeated_frames_are_consistent() -> None:
    short = causal_log_size_ema(
        ["s"],
        ["t"],
        [[1, 2]],
        [[[10, 10, 19, 19], [10, 10, 29, 29]]],
        alpha=0.5,
    )
    long = causal_log_size_ema(
        ["s", "s"],
        ["t", "t"],
        [[1, 2], [1, 2, 3]],
        [
            [[10, 10, 19, 19], [10, 10, 29, 29]],
            [[10, 10, 19, 19], [10, 10, 29, 29], [10, 10, 39, 39]],
        ],
        alpha=0.5,
    )
    np.testing.assert_allclose(short[0], long[0])
    np.testing.assert_allclose(long[0], long[1][:2])


def test_alpha_one_is_identity() -> None:
    boxes = [[[10, 20, 30, 40], [11, 21, 41, 51]]]
    result = causal_log_size_ema(["s"], ["t"], [[1, 2]], boxes, alpha=1.0)
    np.testing.assert_allclose(result[0], boxes[0])
