from __future__ import annotations

import json

import pytest

from operational.integrated_carry_concordance.blind_evaluator import (
    canonical_sha256,
    score_sealed,
    seal_predictions,
    validate_manifest,
)

SHA = "a" * 64


def manifest() -> dict:
    rows = []
    for group in ("g0", "g1"):
        for ordinal in range(2):
            rows.append(
                {
                    "cohort_id": "new",
                    "acquisition_group_id": group,
                    "sequence_id": f"{group}-sequence",
                    "query_id": f"{group}-{ordinal}",
                    "query_timestamp_us": 1_000_000 + ordinal * 100_000,
                    "sensor_frame_timestamp_us": 990_000 + ordinal * 100_000,
                    "query_clock_domain": "unified_monotonic_us",
                    "sensor_clock_domain": "unified_monotonic_us",
                    "sensor_timestamp_is_registered_to_query_clock": True,
                    "clock_registration_sha256": SHA,
                    "camera_id": "front_left",
                    "coordinate_frame_id": "front_left_optical",
                    "image_width_px": 640,
                    "image_height_px": 480,
                    "pixel_coordinate_convention": "xyxy_half_open_pixels",
                    "rgb_source_id": f"rgb/{group}/{ordinal}",
                    "rgb_sha256": SHA,
                    "event_source_id": f"events/{group}/{ordinal}",
                    "event_sha256": SHA,
                    "calibration_source_id": f"calibration/{group}",
                    "calibration_sha256": SHA,
                }
            )
    return {
        "schema": "phase_ttc_integrated_carry_concordance_cohort_v1",
        "status": "RESERVED_TARGET_BLIND",
        "protocol_sha256": SHA,
        "minimum_independent_groups": 2,
        "exposure_audit": {
            "detector_and_rgb_ancestry_enumerated": True,
            "excluded_acquisition_group_ids": ["exposed"],
            "artifacts": [
                {
                    "role": role,
                    "sha256": SHA,
                    "provenance_kind": "trained",
                    "training_acquisition_group_ids": ["exposed"],
                }
                for role in (
                    "detector",
                    "tracker",
                    "learned_rgb",
                    "ttc_teacher",
                    "ssl_pretraining",
                    "normalizer",
                    "calibration",
                )
            ],
        },
        "rows": rows,
    }


def predictions(document: dict) -> list[dict]:
    result = []
    for row in document["rows"]:
        result.append(
            {
                "cohort_id": row["cohort_id"],
                "acquisition_group_id": row["acquisition_group_id"],
                "sequence_id": row["sequence_id"],
                "query_id": row["query_id"],
                "query_timestamp_us": row["query_timestamp_us"],
                "capture_us": row["query_timestamp_us"] - 8_000,
                "available_us": row["query_timestamp_us"] - 4_000,
                "track_id": "track-1",
                "carried_box_xyxy": [0.0, 1.0, 2.0, 3.0],
                "concordance_features": [0.1, 0.2],
                "concordance_decision": "candidate",
                "control_ttc_s": 3.0,
                "candidate_ttc_s": 2.5,
                "failure": None,
            }
        )
    return result


def test_target_free_manifest_and_one_shot_group_score() -> None:
    cohort = manifest()
    validate_manifest(cohort)
    payload, seal = seal_predictions(
        cohort, predictions(cohort), producer_sha256=SHA, evaluator_sha256=SHA
    )
    truths = {
        "schema": "phase_ttc_integrated_carry_concordance_truth_v1",
        "rows": [
            {
                "cohort_id": row["cohort_id"],
                "acquisition_group_id": row["acquisition_group_id"],
                "sequence_id": row["sequence_id"],
                "query_id": row["query_id"],
                "truth_ttc_s": 2.0,
            }
            for row in cohort["rows"]
        ],
    }
    result = score_sealed(payload, seal, truths, bootstrap_replicates=100)
    assert result["status"] == "COMPLETE_ONE_SHOT"
    assert result["population"]["independent_groups_scored"] == 2
    assert result["candidate"]["macro_mae_s"] < result["control"]["macro_mae_s"]
    assert result["truth_sha256"] == canonical_sha256(truths)


def test_rejects_targets_future_frames_and_future_bridge_outputs() -> None:
    cohort = manifest()
    cohort["rows"][0]["truth_path"] = "reserve.json"
    with pytest.raises(ValueError, match="field set|target-like"):
        validate_manifest(cohort)
    cohort = manifest()
    cohort["rows"][0]["sensor_frame_timestamp_us"] = 2_000_000
    with pytest.raises(ValueError, match="future RGB"):
        validate_manifest(cohort)
    cohort = manifest()
    output = predictions(cohort)
    output[0]["available_us"] = output[0]["query_timestamp_us"] + 1
    with pytest.raises(ValueError, match="causal clocks"):
        seal_predictions(cohort, output, producer_sha256=SHA, evaluator_sha256=SHA)


def test_rejects_population_mismatch_and_tampered_seal() -> None:
    cohort = manifest()
    rows = predictions(cohort)
    with pytest.raises(ValueError, match="cohort-complete"):
        seal_predictions(cohort, rows[:-1], producer_sha256=SHA, evaluator_sha256=SHA)
    payload, seal = seal_predictions(cohort, rows, producer_sha256=SHA, evaluator_sha256=SHA)
    seal["prediction_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="seal mismatch"):
        score_sealed(payload, seal, {"schema": "unused", "rows": []})


def test_single_group_is_descriptive_without_bootstrap() -> None:
    cohort = manifest()
    cohort["minimum_independent_groups"] = 1
    cohort["rows"] = [row for row in cohort["rows"] if row["acquisition_group_id"] == "g0"]
    payload, seal = seal_predictions(
        cohort, predictions(cohort), producer_sha256=SHA, evaluator_sha256=SHA
    )
    truths = {
        "schema": "phase_ttc_integrated_carry_concordance_truth_v1",
        "rows": [
            {
                "cohort_id": row["cohort_id"],
                "acquisition_group_id": row["acquisition_group_id"],
                "sequence_id": row["sequence_id"],
                "query_id": row["query_id"],
                "truth_ttc_s": 2.0,
            }
            for row in cohort["rows"]
        ],
    }
    result = score_sealed(payload, seal, truths, bootstrap_replicates=100)
    contrast = result["candidate_minus_control_relative_error_points"]
    assert result["status"] == "COMPLETE_DESCRIPTIVE_PILOT"
    assert contrast["ci95_group_bootstrap"] is None
    assert contrast["seed"] is None
    assert contrast["replicates"] == 0


def test_rejects_unexcluded_training_ancestry() -> None:
    cohort = manifest()
    cohort["exposure_audit"]["artifacts"][0]["training_acquisition_group_ids"] = ["g0"]
    with pytest.raises(ValueError, match="absent from the exclusion"):
        validate_manifest(cohort)


def test_checked_in_manifest_is_blocked_not_reserved() -> None:
    path = "docs/sota_20261121/integrated_carry_concordance/COHORT_MANIFEST.json"
    document = json.loads(open(path, encoding="utf-8").read())
    assert document["status"] == "BLOCKED_NO_CREDIBLE_COHORT"
    assert document["population_frozen"] is False
    assert document["rows"] == []
    with pytest.raises(ValueError, match="not reserved"):
        validate_manifest(document)
