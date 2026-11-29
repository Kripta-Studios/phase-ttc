from __future__ import annotations

import numpy as np

from operational.roi_temporal_ablation.features import expansion_feature, permutation_seed


def test_expansion_is_positive_for_outward_event_cloud() -> None:
    rng = np.random.default_rng(4)
    n = 100
    t = np.arange(2 * n, dtype=np.int64) * 1000
    early = rng.normal(50, 3, (n, 2))
    late = rng.normal(50, 10, (n, 2))
    xy = np.concatenate((early, late))
    value = expansion_feature(
        xy[:, 0],
        xy[:, 1],
        t,
        np.array([0, 0, 100, 100]),
        sample_token="a",
        permuted=False,
    )
    assert value[1] == 1
    assert value[0] > 0


def test_permuted_feature_is_deterministic_and_identity_bound() -> None:
    rng = np.random.default_rng(8)
    xy = rng.uniform(0, 100, (200, 2))
    t = np.arange(200, dtype=np.int64) * 1000
    args = (xy[:, 0], xy[:, 1], t, np.array([0, 0, 100, 100]))
    first = expansion_feature(*args, sample_token="token", permuted=True)
    second = expansion_feature(*args, sample_token="token", permuted=True)
    assert np.array_equal(first, second)
    assert permutation_seed("token") != permutation_seed("other")


def test_invalid_small_roi_event_set_fails_closed() -> None:
    value = expansion_feature(
        np.arange(10),
        np.arange(10),
        np.arange(10),
        np.array([0, 0, 20, 20]),
        sample_token="small",
        permuted=False,
    )
    assert np.array_equal(value, np.zeros(2, np.float32))
