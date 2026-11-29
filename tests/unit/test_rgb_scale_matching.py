"""Contracts for the cheap RGB scale-matching variant."""

from __future__ import annotations

import numpy as np

from operational.rgb_scale_matching.core import (
    ScaleMeasurement,
    history_features,
    measure_crops,
)


def test_identical_textured_crops_select_unit_scale() -> None:
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    boxes = np.asarray([[38, 38, 90, 90], [38, 38, 90, 90]], dtype=np.float64)
    result = measure_crops(
        np.stack((image, image)),
        boxes,
        np.asarray([100_000, 300_000]),
        anchor_us=300_000,
        roi_retained=1.0,
    )
    assert result.photo_valid
    assert result.geometry_valid
    assert abs(result.photo_alpha - 1.0) <= 0.06
    assert result.box_alpha == 1.0


def test_history_uses_only_registered_causal_observation() -> None:
    observation_id = "obs"
    row = {
        "track_id": "track",
        "sample_token": "token",
        "query_time_us": 400_000,
        "producer_frame_count": 2,
        "rgb_anchor_us": 300_000,
        "query_delay_us": 100_000,
        "producer_frame_ids": ["a", "b"],
        "producer_times_us": [100_000, 300_000],
        "producer_available_us": [100_000, 300_000],
        "producer_sensor_times_us": [100_000, 300_000],
        "producer_shards": ["a.tar", "a.tar"],
        "producer_members": ["a.png", "b.png"],
        "producer_boxes_xyxy": [[0, 0, 10, 10], [0, 0, 11, 11]],
        "roi_xyxy": [0, 0, 16, 16],
        "observation_ids": [],
    }
    # The T2 cold-start identity is deterministic but internal; obtain it once,
    # then verify both arms have identical shape/support metadata.
    from e_jepa_ttc.rgb_port.data import history_observations
    from operational.rgb_scale_matching.core import observation_signature

    observation = history_observations(row)[0]
    observation_id = observation_signature(observation)
    values = {
        observation_id: ScaleMeasurement(
            photo_alpha=0.9,
            box_alpha=0.8,
            dt_s=0.2,
            anchor_us=300_000,
            photo_valid=True,
            geometry_valid=True,
            score=0.8,
            margin=0.1,
            roi_retained=1.0,
        )
    }
    photo = history_features(row, values, arm="PHOTO_MS")
    box = history_features(row, values, arm="BOX_MS")
    assert photo.shape == box.shape == (29,)
    assert photo[-1] == box[-1] == np.float32(0.2)
    assert photo[-2] != box[-2]
