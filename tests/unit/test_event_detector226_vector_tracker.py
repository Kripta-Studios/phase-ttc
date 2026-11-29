"""Parity checks for the batch-vectorized persistent tracker."""

from __future__ import annotations

import numpy as np

from e_jepa_ttc.detection.causal_tracker import DetectionObservation
from operational.detector.track_followup.tracker import PersistentCausalTracker
from operational.event_detector226.vector_tracker import VectorCostTracker


def observation(name: str, box: tuple[float, float, float, float]) -> DetectionObservation:
    return DetectionObservation(name, "object", 0.8, box)


def test_vector_costs_match_scalar_pair_costs() -> None:
    tracker = VectorCostTracker(confirm_hits=1)
    predicted = [(0.0, 0.0, 10.0, 12.0), (20.0, 5.0, 35.0, 25.0)]
    detections = [
        observation("a", (1.0, 0.0, 11.0, 12.0)),
        observation("b", (100.0, 100.0, 110.0, 112.0)),
    ]
    actual = tracker._cost_matrix(predicted, ["object", "object"], detections)
    expected = np.asarray(
        [
            [tracker._cost(box, item.event_square) for item in detections]
            for box in predicted
        ],
        dtype=object,
    )
    for row in range(2):
        for column in range(2):
            if expected[row, column] is None:
                assert np.isinf(actual[row, column])
            else:
                assert abs(actual[row, column] - expected[row, column]) <= 1e-15


def test_vector_tracker_preserves_original_ids_and_costs() -> None:
    original = PersistentCausalTracker(confirm_hits=1)
    vector = VectorCostTracker(confirm_hits=1)
    frames = [
        [observation("a", (0, 0, 10, 10)), observation("b", (30, 0, 40, 10))],
        [observation("a", (8, 0, 18, 10)), observation("b", (22, 0, 32, 10))],
        [observation("right", (16, 0, 26, 10)), observation("left", (14, 0, 24, 10))],
    ]
    for index, detections in enumerate(frames):
        left = original.update(index * 100_000, detections).assignments
        right = vector.update(index * 100_000, detections).assignments
        assert [(item.detection.detection_id, item.track.object_id) for item in left] == [
            (item.detection.detection_id, item.track.object_id) for item in right
        ]
        assert [
            (item.detection, item.track, item.association_status, item.ambiguity_reason)
            for item in left
        ] == [
            (item.detection, item.track, item.association_status, item.ambiguity_reason)
            for item in right
        ]
        np.testing.assert_allclose(
            [item.association_cost or 0.0 for item in left],
            [item.association_cost or 0.0 for item in right],
            rtol=0,
            atol=1e-15,
        )
