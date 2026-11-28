"""Independent-cohort preregistration and target-blind evaluator contracts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from operational.independent_cohort import audit, evaluator, protocol


def _planned_manifest() -> dict[str, object]:
    return {
        "schema": "phase_ttc_independent_cohort_v1",
        "status": "planned",
        "created_utc": "2026-11-21T00:00:00Z",
        "known_session_ids": ["FCWD1", "FCWD2", "FCWD3", "eap:2cyv0Oedzg"],
        "sessions": [],
        "freeze": {
            "model_sha256": "1" * 64,
            "detector_sha256": "2" * 64,
            "tracker_sha256": "3" * 64,
            "evaluator_sha256": "4" * 64,
            "delay_policy_sha256": "5" * 64,
        },
        "design": {
            "primary_metric": "session_macro_rte",
            "practical_margin_rte_points": 3.0,
            "ci95_half_width_target_rte_points": 2.0,
            "minimum_independent_sessions": 12,
            "estimated_independent_sessions": 64,
            "sampling_strata": ["approach", "recede", "occlusion", "saturation"],
            "box_modes": ["supplied_immediate", "supplied_delayed_50ms", "detector_real"],
        },
    }


def test_planned_manifest_is_valid_but_reserves_no_sessions() -> None:
    checked = protocol.validate_manifest(_planned_manifest())
    assert checked["status"] == "planned"
    assert checked["sessions"] == []


def test_reserved_manifest_rejects_overlap_or_unverifiable_session() -> None:
    manifest = _planned_manifest()
    manifest["status"] = "reserved"
    manifest["sessions"] = [{"session_id": "FCWD1"}]
    with pytest.raises(ValueError, match="already known"):
        protocol.validate_manifest(manifest)

    manifest["sessions"] = [{"session_id": "NEW-001"}]
    with pytest.raises(ValueError, match="provenance"):
        protocol.validate_manifest(manifest)


def test_three_box_policies_obey_capture_and_availability_times() -> None:
    query = evaluator.Query("q1", "new-session", "car-1", reference_us=1_000_000)
    boxes = [
        evaluator.BoxObservation(
            "new-session", "car-1", 900_000, 900_000, (0, 0, 10, 10), "supplied"
        ),
        evaluator.BoxObservation(
            "new-session", "car-1", 980_000, 980_000, (0, 0, 12, 12), "supplied"
        ),
        evaluator.BoxObservation(
            "new-session", "car-1", 900_000, 940_000, (0, 0, 9, 9), "detector"
        ),
        evaluator.BoxObservation(
            "new-session", "car-1", 970_000, 1_020_000, (0, 0, 11, 11), "detector"
        ),
    ]

    immediate = evaluator.available_history(query, boxes, "supplied_immediate")
    delayed = evaluator.available_history(query, boxes, "supplied_delayed_50ms")
    detected = evaluator.available_history(query, boxes, "detector_real")

    assert [b.capture_us for b in immediate] == [900_000, 980_000]
    assert [b.capture_us for b in delayed] == [900_000]
    assert [b.capture_us for b in detected] == [900_000]


def test_prediction_rows_seal_the_effective_availability_clock_for_each_policy() -> None:
    query = evaluator.Query("q1", "s1", "car", 1_000_000)
    boxes = [
        evaluator.BoxObservation("s1", "car", 800_000, 810_000, (0, 0, 10, 10), "supplied"),
        evaluator.BoxObservation("s1", "car", 900_000, 920_000, (0, 0, 12, 12), "supplied"),
        evaluator.BoxObservation("s1", "car", 800_000, 830_000, (0, 0, 10, 10), "detector"),
        evaluator.BoxObservation("s1", "car", 900_000, 940_000, (0, 0, 12, 12), "detector"),
    ]

    rows = evaluator.run_predictions([query], boxes, lambda _history: 2.0)
    effective = {row.mode: row.last_box_effective_available_us for row in rows}

    assert effective == {
        "supplied_immediate": 900_000,
        "supplied_delayed_50ms": 950_000,
        "detector_real": 940_000,
    }


def test_sealed_evaluator_reports_common_support_coverage_and_failures() -> None:
    queries = [
        evaluator.Query("q1", "s1", "car", 1_000_000),
        evaluator.Query("q2", "s1", "car", 2_000_000),
    ]
    boxes = [
        evaluator.BoxObservation("s1", "car", 800_000, 800_000, (0, 0, 10, 10), "supplied"),
        evaluator.BoxObservation("s1", "car", 950_000, 950_000, (0, 0, 12, 12), "supplied"),
        evaluator.BoxObservation("s1", "car", 800_000, 850_000, (0, 0, 10, 10), "detector"),
        evaluator.BoxObservation("s1", "car", 950_000, 970_000, (0, 0, 12, 12), "detector"),
        evaluator.BoxObservation("s1", "car", 1_900_000, 1_900_000, (0, 0, 15, 15), "supplied"),
        evaluator.BoxObservation("s1", "car", 1_950_000, 1_950_000, (0, 0, 16, 16), "supplied"),
    ]

    def predictor(history: tuple[evaluator.BoxObservation, ...]) -> float:
        return 2.0 if len(history) >= 2 else float("nan")

    rows = evaluator.run_predictions(queries, boxes, predictor, history_us=300_000)
    payload, receipt = evaluator.seal_predictions(
        rows,
        manifest_sha256="1" * 64,
        model_sha256="2" * 64,
        evaluator_sha256="3" * 64,
        delay_policy_sha256="4" * 64,
    )
    assert receipt["prediction_sha256"] == hashlib.sha256(payload).hexdigest()
    assert receipt["targets_read"] is False

    result = evaluator.score_sealed(
        payload, receipt, {"q1": 2.5, "q2": 1.0}, truth_file_sha256="5" * 64
    )
    assert result["eligible_queries"] == 2
    assert result["common_support_queries"] == 1
    assert result["modes"]["supplied_immediate"]["coverage"] == 1.0
    assert result["modes"]["detector_real"]["coverage"] == 0.5
    assert result["modes"]["detector_real"]["failures"] == {"insufficient_history": 1}
    assert result["modes"]["supplied_immediate"]["common_support_rte"] == pytest.approx(20.0)
    assert result["truth_file_sha256"] == "5" * 64
    assert result["prediction_seal"]["manifest_sha256"] == "1" * 64


def test_scoring_rejects_a_modified_prediction_seal() -> None:
    payload, receipt = evaluator.seal_predictions(
        [],
        manifest_sha256="1" * 64,
        model_sha256="2" * 64,
        evaluator_sha256="3" * 64,
        delay_policy_sha256="4" * 64,
    )
    with pytest.raises(ValueError, match="seal"):
        evaluator.score_sealed(payload + b" ", receipt, {}, truth_file_sha256="5" * 64)


def test_scoring_rejects_an_unbound_or_label_exposed_seal_receipt() -> None:
    payload, receipt = evaluator.seal_predictions(
        [],
        manifest_sha256="1" * 64,
        model_sha256="2" * 64,
        evaluator_sha256="3" * 64,
        delay_policy_sha256="4" * 64,
    )
    receipt["targets_read"] = True
    with pytest.raises(ValueError, match="target-blind"):
        evaluator.score_sealed(payload, receipt, {}, truth_file_sha256="5" * 64)

    receipt["targets_read"] = False
    receipt.pop("sealed_utc")
    with pytest.raises(ValueError, match="sealed UTC"):
        evaluator.score_sealed(payload, receipt, {}, truth_file_sha256="5" * 64)


def test_scoring_rejects_a_sealed_row_with_a_noncausal_effective_clock() -> None:
    rows = [
        evaluator.PredictionRow(
            "q1",
            "s1",
            1_000_000,
            mode,
            True,
            2.0,
            None,
            2,
            980_000,
            980_000,
            1_030_000 if mode == "supplied_delayed_50ms" else 980_000,
        )
        for mode in evaluator.BOX_MODES
    ]
    payload, receipt = evaluator.seal_predictions(
        rows,
        manifest_sha256="1" * 64,
        model_sha256="2" * 64,
        evaluator_sha256="3" * 64,
        delay_policy_sha256="4" * 64,
    )

    with pytest.raises(ValueError, match="effective availability"):
        evaluator.score_sealed(payload, receipt, {"q1": 2.5}, truth_file_sha256="5" * 64)


def test_scoring_rejects_modes_with_different_query_populations() -> None:
    rows = [
        evaluator.PredictionRow(
            "q1",
            "s1",
            1_000_000,
            mode,
            True,
            2.0,
            None,
            2,
            900_000,
            950_000,
            900_000 if mode == "supplied_immediate" else 950_000,
        )
        for mode in evaluator.BOX_MODES[:-1]
    ]
    payload, receipt = evaluator.seal_predictions(
        rows,
        manifest_sha256="1" * 64,
        model_sha256="2" * 64,
        evaluator_sha256="3" * 64,
        delay_policy_sha256="4" * 64,
    )
    with pytest.raises(ValueError, match="identical query populations"):
        evaluator.score_sealed(payload, receipt, {"q1": 2.5}, truth_file_sha256="5" * 64)


def _confirmatory_rows(
    definitions: list[tuple[str, str, float | None]],
) -> tuple[bytes, dict[str, object]]:
    rows = []
    for query_id, session_id, prediction in definitions:
        for mode in evaluator.BOX_MODES:
            emitted = prediction is not None
            rows.append(
                evaluator.PredictionRow(
                    query_id,
                    session_id,
                    1_000_000,
                    mode,
                    True,
                    prediction if emitted else None,
                    None if emitted else "insufficient_history",
                    2 if emitted else 0,
                    900_000 if emitted else None,
                    900_000 if emitted else None,
                    (
                        950_000
                        if emitted and mode == "supplied_delayed_50ms"
                        else 900_000
                        if emitted
                        else None
                    ),
                )
            )
    return evaluator.seal_predictions(
        rows,
        manifest_sha256="1" * 64,
        model_sha256="2" * 64,
        evaluator_sha256="3" * 64,
        delay_policy_sha256="4" * 64,
        freeze_receipt=_freeze_receipt(),
    )


def _freeze_receipt() -> dict[str, object]:
    return {
        "schema": "phase_ttc_confirmatory_freeze_v1",
        "status": "APPROVED",
        "approved_manifest_sha256": "1" * 64,
        "model_sha256s": ["2" * 64, "6" * 64],
        "detector_sha256": "7" * 64,
        "tracker_association_sha256": "8" * 64,
        "policy_sha256": "4" * 64,
        "evaluator_sha256": "3" * 64,
    }


def _confirmatory_score(
    payload: bytes,
    receipt: dict[str, object],
    truths: bytes,
    **kwargs: object,
) -> dict[str, object]:
    return evaluator.score_sealed_confirmatory(
        payload,
        receipt,
        truths,
        expected_freeze_receipt=_freeze_receipt(),
        **kwargs,
    )


def _truth_bytes(rows: list[dict[str, object]], *, indent: int | None = None) -> bytes:
    return json.dumps(
        {"schema": "phase_ttc_independent_truth_v2", "rows": rows},
        sort_keys=True,
        indent=indent,
    ).encode()


def _truth_row(
    query_id: str,
    session_id: str,
    eligibility: str,
    truth: float | None,
    *,
    occlusion: str = "not_occluded",
    saturation: str = "not_saturated",
) -> dict[str, object]:
    return {
        "query_id": query_id,
        "session_id": session_id,
        "eligibility": eligibility,
        "truth_ttc_s": truth,
        "occlusion": occlusion,
        "saturation": saturation,
    }


def test_confirmatory_scoring_hashes_the_actual_truth_bytes() -> None:
    """Catches trusting a caller-provided digest instead of the truth payload scored."""
    payload, receipt = _confirmatory_rows([("q1", "s1", 2.0)])
    rows = [_truth_row("q1", "s1", "regression_eligible", 2.5)]
    compact = _truth_bytes(rows)
    indented = _truth_bytes(rows, indent=2)

    compact_result = _confirmatory_score(
        payload, receipt, compact, bootstrap_replicates=32, bootstrap_seed=7
    )
    indented_result = _confirmatory_score(
        payload, receipt, indented, bootstrap_replicates=32, bootstrap_seed=7
    )

    assert compact_result["truth_payload_sha256"] == hashlib.sha256(compact).hexdigest()
    assert indented_result["truth_payload_sha256"] == hashlib.sha256(indented).hexdigest()
    assert compact_result["truth_payload_sha256"] != indented_result["truth_payload_sha256"]


def test_confirmatory_scoring_uses_session_macro_rte_and_session_bootstrap() -> None:
    """Catches query-weighted RTE and query-level bootstrap in the confirmatory route."""
    definitions = [
        ("a1", "session-a", 2.0),
        ("b1", "session-b", 2.0),
        ("b2", "session-b", 2.0),
        ("b3", "session-b", 2.0),
    ]
    payload, receipt = _confirmatory_rows(definitions)
    truths = _truth_bytes(
        [
            _truth_row("a1", "session-a", "regression_eligible", 1.0),
            _truth_row("b1", "session-b", "regression_eligible", 2.0),
            _truth_row("b2", "session-b", "regression_eligible", 2.0),
            _truth_row("b3", "session-b", "regression_eligible", 2.0),
        ]
    )

    result = _confirmatory_score(
        payload, receipt, truths, bootstrap_replicates=1_000, bootstrap_seed=11
    )

    mode = result["modes"]["supplied_immediate"]
    assert mode["regression"]["session_rte"] == {
        "session-a": 100.0,
        "session-b": 0.0,
    }
    assert mode["regression"]["macro_session_rte"] == pytest.approx(50.0)
    assert mode["regression"]["bootstrap_unit"] == "session"
    assert mode["regression"]["bootstrap_replicates"] == 1_000
    assert mode["regression"]["ci95"] == pytest.approx([0.0, 100.0])


def test_confirmatory_scoring_separates_operational_coverage_from_censored_regression() -> None:
    """Catches treating a censored truth as a detector failure or a regression label."""
    payload, receipt = _confirmatory_rows([("q1", "s1", 2.0), ("q2", "s1", None)])
    truths = _truth_bytes(
        [
            _truth_row(
                "q1",
                "s1",
                "regression_eligible",
                2.5,
                occlusion="occluded",
                saturation="saturated",
            ),
            _truth_row("q2", "s1", "censored_near_zero_speed", None),
        ]
    )

    result = _confirmatory_score(
        payload, receipt, truths, bootstrap_replicates=32, bootstrap_seed=3
    )

    assert result["population"] == {
        "offered_queries": 2,
        "operationally_eligible_queries": 2,
        "operationally_ineligible_queries": 0,
        "regression_eligible_queries": 1,
        "censored_queries": 1,
        "truth_ineligible_queries": 0,
        "operational_regression_eligible_queries": 1,
        "operational_censored_queries": 1,
        "operational": {"eligible": 2, "ineligible": 0},
        "truth": {
            "regression_eligible": 1,
            "censored_near_zero_speed": 1,
            "truth_ineligible": 0,
        },
        "operational_by_truth": {
            "eligible": {
                "regression_eligible": 1,
                "censored_near_zero_speed": 1,
                "truth_ineligible": 0,
            },
            "ineligible": {
                "regression_eligible": 0,
                "censored_near_zero_speed": 0,
                "truth_ineligible": 0,
            },
        },
        "occlusion": {"not_occluded": 1, "occluded": 1},
        "saturation": {"not_saturated": 1, "saturated": 1},
    }
    mode = result["modes"]["detector_real"]
    assert mode["coverage"] == {
        "denominator": 2,
        "emitted_queries": 1,
        "rate": 0.5,
    }
    assert mode["regression"]["eligible_queries"] == 1
    assert mode["regression"]["emitted_queries"] == 1
    assert mode["regression"]["coverage"] == 1.0
    assert mode["failures"] == {"insufficient_history": 1}


def test_confirmatory_scoring_rejects_truth_population_or_eligibility_mismatch() -> None:
    """Catches silently dropping offers or accepting numeric labels for censored rows."""
    payload, receipt = _confirmatory_rows([("q1", "s1", 2.0), ("q2", "s1", 2.0)])
    missing = _truth_bytes([_truth_row("q1", "s1", "regression_eligible", 2.5)])
    with pytest.raises(ValueError, match="exact query population"):
        _confirmatory_score(payload, receipt, missing)

    mislabeled = _truth_bytes(
        [
            _truth_row("q1", "s1", "regression_eligible", 2.5),
            _truth_row("q2", "s1", "censored_near_zero_speed", 100.0),
        ]
    )
    with pytest.raises(ValueError, match="must not carry TTC"):
        _confirmatory_score(payload, receipt, mislabeled)


def test_confirmatory_scoring_requires_exact_independent_freeze_receipt() -> None:
    payload, receipt = _confirmatory_rows([("q1", "s1", 2.0)])
    truths = _truth_bytes([_truth_row("q1", "s1", "regression_eligible", 2.5)])

    with pytest.raises(TypeError, match="expected_freeze_receipt"):
        evaluator.score_sealed_confirmatory(payload, receipt, truths)

    tampered = _freeze_receipt()
    tampered["detector_sha256"] = "9" * 64
    with pytest.raises(ValueError, match="freeze receipt"):
        evaluator.score_sealed_confirmatory(
            payload, receipt, truths, expected_freeze_receipt=tampered
        )

    incomplete = _freeze_receipt()
    incomplete.pop("tracker_association_sha256")
    with pytest.raises(ValueError, match="tracker_association_sha256"):
        evaluator.score_sealed_confirmatory(
            payload, receipt, truths, expected_freeze_receipt=incomplete
        )


@pytest.mark.parametrize(
    ("prediction", "failure"),
    [(2.0, "insufficient_history"), (None, None), (None, "")],
)
def test_confirmatory_scoring_rejects_ambiguous_prediction_rows(
    prediction: float | None, failure: str | None
) -> None:
    payload, receipt = _confirmatory_rows([("q1", "s1", 2.0)])
    document = json.loads(payload)
    document["rows"][0]["prediction_ttc_s"] = prediction
    document["rows"][0]["failure"] = failure
    tampered_payload = json.dumps(
        document, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    receipt["prediction_sha256"] = hashlib.sha256(tampered_payload).hexdigest()
    truths = _truth_bytes([_truth_row("q1", "s1", "regression_eligible", 2.5)])

    with pytest.raises(ValueError, match="prediction row"):
        _confirmatory_score(tampered_payload, receipt, truths)


def test_confirmatory_population_reconciles_truth_and_operational_denominators() -> None:
    payload, receipt = _confirmatory_rows([("q1", "s1", 2.0), ("q2", "s1", 2.0), ("q3", "s2", 2.0)])
    document = json.loads(payload)
    for row in document["rows"]:
        if row["query_id"] == "q3":
            row["eligible"] = False
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    receipt["prediction_sha256"] = hashlib.sha256(payload).hexdigest()
    truths = _truth_bytes(
        [
            _truth_row("q1", "s1", "regression_eligible", 2.5),
            _truth_row("q2", "s1", "censored_near_zero_speed", None),
            _truth_row("q3", "s2", "truth_ineligible", None),
        ]
    )

    population = _confirmatory_score(payload, receipt, truths)["population"]
    assert population["operational"] == {"eligible": 2, "ineligible": 1}
    assert population["truth"] == {
        "regression_eligible": 1,
        "censored_near_zero_speed": 1,
        "truth_ineligible": 1,
    }
    assert population["operational_by_truth"] == {
        "eligible": {
            "regression_eligible": 1,
            "censored_near_zero_speed": 1,
            "truth_ineligible": 0,
        },
        "ineligible": {
            "regression_eligible": 0,
            "censored_near_zero_speed": 0,
            "truth_ineligible": 1,
        },
    }


def test_fcwd_audit_preserves_630_597_33_and_content_failures() -> None:
    report = audit.fcwd_audit(
        "docs/sota_20261118/second_benchmark/RESULTS.json",
        "docs/sota_20261118/saturation_scale/FCWD_RESULTS.json",
    )
    assert report["anchors"] == 630
    assert report["scorable"] == 597
    assert report["outside_truth_support"] == 33
    assert report["content_invalid"] == 14
    assert report["content_scale_mean_per_sequence_rte_rounded_1dp"] == {
        "FCWD1": 25.4,
        "FCWD2": 12.4,
        "FCWD3": 10.4,
    }
    assert all(
        delta > 0 for delta in report["content_invalid_delta_vs_no_content_by_seed"].values()
    )
    checked_in = protocol.load_json("docs/sota_20261121/independent_cohort/FCWD_AUDIT.json")
    assert checked_in == report


def test_fcwd_source_hash_is_stable_across_checkout_line_endings(tmp_path: Path) -> None:
    src = Path("docs/sota_20261118/second_benchmark/RESULTS.json")
    paired = Path("docs/sota_20261118/saturation_scale/FCWD_RESULTS.json")
    lf = src.read_bytes().replace(b"\r\n", b"\n")
    copy = tmp_path / src.name
    copy.write_bytes(lf)
    observed = audit.fcwd_audit(copy, paired)
    copy.write_bytes(lf.replace(b"\n", b"\r\n"))
    assert audit.fcwd_audit(copy, paired) == observed


def test_checked_in_manifest_and_inventory_do_not_claim_an_independent_session() -> None:
    manifest = protocol.load_manifest("docs/sota_20261121/independent_cohort/PREREGISTRATION.json")
    assert manifest["status"] == "planned" and manifest["sessions"] == []
    inventory = protocol.load_json("docs/sota_20261121/independent_cohort/DATASET_AUDIT.json")
    assert not any(item["independent_cohort_eligible"] for item in inventory["datasets"])


def test_boreas_shortlist_is_one_session_not_37_independent_sessions() -> None:
    candidate = protocol.load_json("docs/sota_20261121/independent_cohort/BOREAS_CANDIDATE.json")
    assert candidate["selection"]["obj_train_scene_intervals"] == 37
    assert candidate["selection"]["physical_session_count"] == 1
    assert candidate["status"] == "metadata_shortlisted_not_reserved"
    assert protocol.canonical_sha256(candidate["selection"]) == candidate["selection_sha256"]
