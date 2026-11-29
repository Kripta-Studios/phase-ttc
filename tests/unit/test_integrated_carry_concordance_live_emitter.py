from __future__ import annotations

import copy

import pytest

from operational.integrated_carry_concordance.live_emitter import validate_manifest


def _manifest() -> dict:
    source = {"identity": "id", "path": "relative", "sha256": "a" * 64}
    return {
        "schema": "phase_ttc_label_free_live_manifest_v1",
        "rows": [
            {
                "cohort_id": "development",
                "acquisition_group_id": "sequence",
                "sequence_id": "sequence",
                "query_id": "sequence:100:track",
                "query_timestamp_us": 100,
                "sensor_frame_timestamp_us": 10,
                "rgb_source": copy.deepcopy(source),
                "event_source": copy.deepcopy(source),
                "calibration_source": copy.deepcopy(source),
            }
        ],
    }


def test_live_manifest_rejects_unknown_and_label_keys() -> None:
    value = _manifest()
    value["rows"][0]["target_ttc"] = 1.0
    with pytest.raises(ValueError, match="label-bearing"):
        validate_manifest(value)


def test_live_manifest_rejects_duplicate_object_query_keys() -> None:
    value = _manifest()
    value["rows"].append(copy.deepcopy(value["rows"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        validate_manifest(value)


def test_live_manifest_does_not_order_distinct_raw_clock_domains() -> None:
    value = _manifest()
    value["rows"][0]["sensor_frame_timestamp_us"] = 10_000
    assert validate_manifest(value) == value["rows"]
