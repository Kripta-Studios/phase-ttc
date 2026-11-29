from __future__ import annotations

import json
from pathlib import Path

import pytest

from e_jepa_ttc.detection.causal_tracker import DetectionObservation
from operational.detector.track_followup.run import (
    assert_same_box_multisets,
    observations_from_projected,
    paired_ttc_support,
    verify_seal_then_load_references,
    write_prediction_seal,
)
from operational.detector.track_followup.tracker import PersistentCausalTracker


def detection(
    name: str, box: tuple[float, float, float, float], cls: str = "car"
) -> DetectionObservation:
    return DetectionObservation(name, cls, 0.8, box)


def test_constant_velocity_global_assignment_preserves_crossing_identities() -> None:
    tracker = PersistentCausalTracker(confirm_hits=1)
    first = tracker.update(
        0,
        [detection("a", (0, 0, 10, 10)), detection("b", (30, 0, 40, 10))],
    )
    second = tracker.update(
        100_000,
        [detection("a", (8, 0, 18, 10)), detection("b", (22, 0, 32, 10))],
    )
    third = tracker.update(
        200_000,
        [detection("right", (16, 0, 26, 10)), detection("left", (14, 0, 24, 10))],
    )
    first_ids = {item.detection.detection_id: item.track.object_id for item in first.assignments}
    second_ids = {item.detection.detection_id: item.track.object_id for item in second.assignments}
    third_ids = {item.detection.detection_id: item.track.object_id for item in third.assignments}
    assert second_ids == first_ids
    assert third_ids["right"] == first_ids["a"]
    assert third_ids["left"] == first_ids["b"]


def test_lost_track_is_reattached_within_ttl_without_emitting_predicted_box() -> None:
    tracker = PersistentCausalTracker(confirm_hits=1, lost_ttl_frames=2)
    first = tracker.update(0, [detection("a", (10, 10, 20, 20))])
    original_id = first.assignments[0].track.object_id
    assert tracker.update(100_000, []).assignments == ()
    assert tracker.update(200_000, []).assignments == ()
    recovered = tracker.update(300_000, [detection("b", (11, 10, 21, 20))])
    assert len(recovered.assignments) == 1
    assert recovered.assignments[0].track.object_id == original_id
    assert recovered.assignments[0].detection.event_square == (11, 10, 21, 20)


def test_class_and_spatial_gates_create_new_tracks() -> None:
    tracker = PersistentCausalTracker(confirm_hits=1)
    first = tracker.update(0, [detection("a", (0, 0, 10, 10))])
    old_id = first.assignments[0].track.object_id
    wrong_class = tracker.update(100_000, [detection("b", (1, 0, 11, 10), "pedestrian")])
    far = tracker.update(200_000, [detection("c", (100, 0, 110, 10), "pedestrian")])
    assert wrong_class.assignments[0].track.object_id != old_id
    assert far.assignments[0].association_status == "new"


def test_large_timestamp_gap_closes_history() -> None:
    tracker = PersistentCausalTracker(confirm_hits=1, max_gap_us=150_000)
    first = tracker.update(0, [detection("a", (0, 0, 10, 10))])
    later = tracker.update(200_000, [detection("b", (0, 0, 10, 10))])
    assert later.assignments[0].track.object_id != first.assignments[0].track.object_id


def test_detection_order_does_not_change_geometric_assignment() -> None:
    def run(reverse: bool) -> dict[tuple[float, float, float, float], str]:
        tracker = PersistentCausalTracker(confirm_hits=1)
        tracker.update(
            0,
            [detection("a", (0, 0, 10, 10)), detection("b", (30, 0, 40, 10))],
        )
        current = [detection("x", (1, 0, 11, 10)), detection("y", (29, 0, 39, 10))]
        update = tracker.update(100_000, list(reversed(current)) if reverse else current)
        return {item.detection.event_square: item.track.object_id for item in update.assignments}

    assert run(False) == run(True)


def test_every_detection_is_emitted_once() -> None:
    tracker = PersistentCausalTracker(confirm_hits=1)
    detections = [
        detection("a", (0, 0, 10, 10)),
        detection("b", (1, 0, 11, 10)),
        detection("c", (2, 0, 12, 10)),
    ]
    update = tracker.update(0, detections)
    assert [item.detection for item in update.assignments] == detections


def test_mutated_contract_aborts_before_reference_loader(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.json"
    seal = tmp_path / "seal.json"
    predictions.write_text('{"frames": {}}\n', encoding="utf-8")
    contract = {"protocol_sha256": "before", "maximum_regions": 32}
    write_prediction_seal(predictions, seal, contract)
    called = False

    def load_references() -> object:
        nonlocal called
        called = True
        return object()

    with pytest.raises(ValueError, match="contract"):
        verify_seal_then_load_references(
            predictions,
            seal,
            {"protocol_sha256": "changed", "maximum_regions": 32},
            load_references,
        )
    assert called is False


def test_mutated_prediction_aborts_before_reference_loader(tmp_path: Path) -> None:
    predictions = tmp_path / "predictions.json"
    seal = tmp_path / "seal.json"
    predictions.write_text('{"frames": {}}\n', encoding="utf-8")
    contract = {"protocol_sha256": "fixed"}
    write_prediction_seal(predictions, seal, contract)
    predictions.write_text('{"frames": {"changed": true}}\n', encoding="utf-8")
    called = False

    def load_references() -> object:
        nonlocal called
        called = True
        return object()

    with pytest.raises(ValueError, match="prediction"):
        verify_seal_then_load_references(predictions, seal, contract, load_references)
    assert called is False


def test_box_multisets_require_exact_same_population() -> None:
    original = {"seq": {"1": [{"box": [0.0, 0.0, 10.0, 10.0]}]}}
    reordered = {
        "seq": {
            "1": [
                {"box": [20.0, 0.0, 30.0, 10.0]},
                {"box": [0.0, 0.0, 10.0, 10.0]},
            ]
        }
    }
    original_two = json.loads(json.dumps(reordered))
    original_two["seq"]["1"].reverse()
    assert_same_box_multisets(reordered, original_two)
    with pytest.raises(ValueError, match="box multiset"):
        assert_same_box_multisets(original, reordered)


def test_projected_predictions_become_measured_observations_without_box_change() -> None:
    prediction = {"class_name": "car", "score": 0.75}
    projected = [(prediction, (1.0, 2.0, 11.0, 12.0))]
    observations = observations_from_projected(projected)
    assert len(observations) == 1
    assert observations[0].detection_id == "0"
    assert observations[0].class_name == "car"
    assert observations[0].score == 0.75
    assert observations[0].event_square == (1.0, 2.0, 11.0, 12.0)
    assert observations[0].roi_source == "measured"


def test_paired_support_separates_common_new_and_lost_with_literal_mae() -> None:
    truth = {
        "seq": {
            "1": [
                {"id": "a", "box": [0, 0, 10, 10], "ttc": 2.0},
                {"id": "b", "box": [20, 0, 30, 10], "ttc": 4.0},
            ]
        }
    }
    original = {
        "seq": {
            "1": [
                {"id": "o1", "box": [0, 0, 10, 10], "ttc": {"GEO_LEARNED": 3.0}},
                {"id": "o2", "box": [20, 0, 30, 10], "ttc": {}},
            ]
        }
    }
    followup = {
        "seq": {
            "1": [
                {"id": "f1", "box": [0, 0, 10, 10], "ttc": {"GEO_LEARNED": 2.5}},
                {"id": "f2", "box": [20, 0, 30, 10], "ttc": {"GEO_LEARNED": 6.0}},
            ]
        }
    }
    details = paired_ttc_support(followup, original, truth, 0.5, "GEO_LEARNED")
    assert details == {
        "common": 1,
        "newly_covered": 1,
        "lost": 0,
        "followup_common_mae_seconds": 0.5,
        "original_common_mae_seconds": 1.0,
        "newly_covered_mae_seconds": 2.0,
        "lost_original_mae_seconds": None,
    }
