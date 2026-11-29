"""Parity tests for the opt-in allocation-free track predictor."""

from __future__ import annotations

import numpy as np

from e_jepa_ttc.detection.causal_tracker import DetectionObservation
from operational.event_detector226.vector_predict_tracker import FastPredictVectorTracker
from operational.event_detector226.vector_tracker import VectorCostTracker


def detection(name: str, box: tuple[float, float, float, float]) -> DetectionObservation:
    return DetectionObservation(name, "object", 0.8, box)


def test_fast_predictor_preserves_crossing_outputs() -> None:
    frozen = VectorCostTracker(confirm_hits=1)
    fast = FastPredictVectorTracker(confirm_hits=1)
    frames = [
        [detection("a", (0, 0, 10, 10)), detection("b", (30, 0, 40, 10))],
        [detection("a", (8, 0, 18, 10)), detection("b", (22, 0, 32, 10))],
        [detection("right", (16, 0, 26, 10)), detection("left", (14, 0, 24, 10))],
    ]
    for index, observations in enumerate(frames):
        left = frozen.update(index * 100_000, observations)
        right = fast.update(index * 100_000, observations)
        assert left.timestamp_us == right.timestamp_us
        assert left.tracks == right.tracks
        assert [
            (item.detection, item.track, item.association_status, item.ambiguity_reason)
            for item in left.assignments
        ] == [
            (item.detection, item.track, item.association_status, item.ambiguity_reason)
            for item in right.assignments
        ]
        np.testing.assert_allclose(
            [item.association_cost or 0.0 for item in left.assignments],
            [item.association_cost or 0.0 for item in right.assignments],
            rtol=0,
            atol=1e-15,
        )
