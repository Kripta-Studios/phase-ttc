from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from operational.detector.motion import (
    MotionConfig,
    coherent_motion_proposals,
    read_sealed_predictions,
    write_sealed_predictions,
)


def _moving_square(left: int, *, size: int = 2, shape: tuple[int, int] = (24, 24)) -> np.ndarray:
    image = np.zeros(shape, dtype=np.float32)
    image[8 : 8 + size, left : left + size] = 2.0
    return image


def test_coherent_motion_keeps_activity_repeated_along_a_local_path() -> None:
    maps = [_moving_square(3, size=6), _moving_square(4, size=6), _moving_square(5, size=6)]
    config = MotionConfig(
        grid_size=8,
        coherence_radius_cells=2,
        minimum_support=2,
        global_shift_radius_cells=0,
    )

    proposals = coherent_motion_proposals(maps, config)

    assert proposals
    left, top, right, bottom = proposals[0]
    assert left <= 10 * config.grid_size <= right
    assert top <= 8 * config.grid_size <= bottom


def test_coherent_motion_rejects_a_spatially_unrelated_transient() -> None:
    maps = [_moving_square(3), _moving_square(4), _moving_square(18)]
    config = MotionConfig(
        grid_size=8,
        coherence_radius_cells=2,
        minimum_support=2,
        global_shift_radius_cells=0,
        minimum_component_cells=1,
        closing_iterations=0,
    )

    assert coherent_motion_proposals(maps, config) == []


def test_proposal_budget_is_deterministic_and_never_exceeds_32() -> None:
    first = np.zeros((80, 80), dtype=np.float32)
    second = np.zeros_like(first)
    third = np.zeros_like(first)
    for row in range(1, 79, 3):
        for column in range(1, 77, 3):
            first[row, column] = 2
            second[row, column + 1] = 2
            third[row, column + 2] = 2
    config = MotionConfig(
        grid_size=8,
        coherence_radius_cells=2,
        minimum_support=2,
        minimum_component_cells=1,
        closing_iterations=0,
        global_shift_radius_cells=0,
    )

    forward = coherent_motion_proposals([first, second, third], config)
    repeated = coherent_motion_proposals([first, second, third], config)

    assert len(forward) == 32
    assert forward == repeated


def test_future_map_cannot_change_a_prefix_prediction() -> None:
    prefix = [_moving_square(3), _moving_square(4), _moving_square(5)]
    future = _moving_square(18)
    config = MotionConfig(
        grid_size=8,
        coherence_radius_cells=2,
        minimum_support=2,
        global_shift_radius_cells=0,
    )

    before = coherent_motion_proposals(prefix, config)
    future[:] = 1000

    assert coherent_motion_proposals(prefix, config) == before


def test_predictions_are_verified_before_the_reference_loader_is_called(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.json"
    seal = tmp_path / "seal.json"
    write_sealed_predictions(
        predictions,
        seal,
        {"frames": {"development-sequence": {"100": []}}},
        protocol_sha256="protocol-digest",
    )
    receipt = json.loads(seal.read_text(encoding="utf-8"))
    assert len(receipt["implementation_sha256"]) == 64
    assert len(receipt["predictions_sha256"]) == 64
    payload = json.loads(predictions.read_text(encoding="utf-8"))
    payload["frames"]["development-sequence"]["100"] = [{"box": [0, 0, 1, 1]}]
    predictions.write_text(json.dumps(payload), encoding="utf-8")
    opened = False

    def open_references() -> object:
        nonlocal opened
        opened = True
        return object()

    with pytest.raises(ValueError, match="prediction seal mismatch"):
        read_sealed_predictions(
            predictions,
            seal,
            open_references,
            expected_protocol_sha256="protocol-digest",
        )
    assert not opened


def test_protocol_mismatch_is_rejected_before_references_open(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.json"
    seal = tmp_path / "seal.json"
    write_sealed_predictions(
        predictions,
        seal,
        {"frames": {}},
        protocol_sha256="frozen-protocol",
    )
    opened = False

    def open_references() -> object:
        nonlocal opened
        opened = True
        return object()

    with pytest.raises(ValueError, match="protocol seal mismatch"):
        read_sealed_predictions(
            predictions,
            seal,
            open_references,
            expected_protocol_sha256="altered-protocol",
        )
    assert not opened

