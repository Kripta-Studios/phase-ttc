"""Tests for deterministic sequence-balanced panel selection."""

import numpy as np

from operational.dev32_outer.compact_panel import balanced_positions


def test_balanced_positions_are_temporally_spread_and_balanced() -> None:
    groups = np.asarray(["a"] * 8 + ["b"] * 8)
    times = np.asarray(list(range(8)) + list(range(100, 108)))
    selected = balanced_positions(groups, times, 6)
    assert len(selected) == 6
    assert np.unique(selected).size == 6
    assert (groups[selected] == "a").sum() == 3
    assert (groups[selected] == "b").sum() == 3
    assert times[selected].min() > 0
    assert times[selected].max() < 107
