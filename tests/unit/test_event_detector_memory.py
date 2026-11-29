"""Unit tests for the preregistered detector-memory selection."""

import numpy as np

from operational.event_detector_memory.selection import (
    compete,
    correct_box,
    memory_rows,
    proposal_arms,
)


def test_memory_decay_and_shared_candidates() -> None:
    previous = [[0, 0, 40, 40, 0.8]]
    raster = np.zeros((2, 180, 320), dtype=np.uint8)
    assert memory_rows(previous) == [[0.0, 0.0, 40.0, 40.0, 0.76]]
    arms = proposal_arms([], [], previous, raster)
    assert arms["carry_previous"] == arms["event_corrected_previous"]


def test_competition_prefers_higher_score_across_sources() -> None:
    current = [[0, 0, 20, 20, 0.5], [100, 100, 120, 120, 0.4]]
    memory = [[1, 1, 21, 21, 0.7]]
    assert compete(current, memory) == [
        [1.0, 1.0, 21.0, 21.0, 0.7],
        [100.0, 100.0, 120.0, 120.0, 0.4],
    ]


def test_event_correction_moves_toward_activity_with_bounded_change() -> None:
    raster = np.zeros((2, 180, 320), dtype=np.uint8)
    raster[:, 20:30, 25:35] = 10
    row = [80.0, 80.0, 120.0, 120.0, 0.9]
    corrected = correct_box(row, raster)
    assert corrected[0] > row[0]
    assert corrected[2] > row[2]
    assert 30.0 <= corrected[2] - corrected[0] <= 50.0
    assert corrected[4] == row[4]


def test_correction_without_activity_is_identity() -> None:
    raster = np.zeros((2, 180, 320), dtype=np.uint8)
    row = [80.0, 80.0, 120.0, 120.0, 0.9]
    assert correct_box(row, raster) == row
