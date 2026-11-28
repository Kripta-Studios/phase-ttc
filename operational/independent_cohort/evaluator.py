"""Target-blind prediction sealing and one-shot scoring for three causal box policies."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np

BoxMode = Literal["supplied_immediate", "supplied_delayed_50ms", "detector_real"]
BOX_MODES: tuple[BoxMode, ...] = (
    "supplied_immediate",
    "supplied_delayed_50ms",
    "detector_real",
)


@dataclass(frozen=True)
class Query:
    """One preregistered population anchor; it intentionally contains no TTC label."""

    query_id: str
    session_id: str
    object_id: str
    reference_us: int
    eligible: bool = True


@dataclass(frozen=True)
class BoxObservation:
    """A box with distinct capture and operational availability timestamps."""

    session_id: str
    object_id: str
    capture_us: int
    available_us: int
    bbox_xyxy: tuple[float, float, float, float]
    source: Literal["supplied", "detector"]


@dataclass(frozen=True)
class PredictionRow:
    """A target-free prediction or an explicit operational failure."""

    query_id: str
    session_id: str
    reference_us: int
    mode: BoxMode
    eligible: bool
    prediction_ttc_s: float | None
    failure: str | None
    box_count: int
    last_box_capture_us: int | None
    last_box_available_us: int | None
    last_box_effective_available_us: int | None


def _effective_available_us(box: BoxObservation, mode: BoxMode) -> int:
    if mode == "supplied_immediate":
        return box.capture_us
    if mode == "supplied_delayed_50ms":
        return box.capture_us + 50_000
    return box.available_us


def available_history(
    query: Query,
    observations: Iterable[BoxObservation],
    mode: BoxMode,
    *,
    history_us: int = 600_000,
) -> tuple[BoxObservation, ...]:
    """Select only boxes captured and available by the query under ``mode``."""
    if mode not in BOX_MODES:
        raise ValueError(f"unknown box mode: {mode}")
    expected_source = "detector" if mode == "detector_real" else "supplied"
    selected: list[BoxObservation] = []
    for box in observations:
        if (
            box.source != expected_source
            or box.session_id != query.session_id
            or box.object_id != query.object_id
            or box.capture_us > query.reference_us
            or box.capture_us < query.reference_us - history_us
        ):
            continue
        effective_available = _effective_available_us(box, mode)
        if effective_available <= query.reference_us:
            selected.append(box)
    return tuple(sorted(selected, key=lambda box: (box.capture_us, box.available_us)))


def run_predictions(
    queries: Sequence[Query],
    observations: Sequence[BoxObservation],
    predictor: Callable[[tuple[BoxObservation, ...]], float],
    *,
    history_us: int = 600_000,
    minimum_boxes: int = 2,
    prediction_range_s: tuple[float, float] = (-60.0, 60.0),
) -> list[PredictionRow]:
    """Run one frozen predictor at identical anchors for all three box policies."""
    rows: list[PredictionRow] = []
    for query in queries:
        for mode in BOX_MODES:
            history = available_history(query, observations, mode, history_us=history_us)
            failure: str | None = None
            prediction: float | None = None
            if len(history) < minimum_boxes:
                failure = "insufficient_history"
            else:
                candidate = float(predictor(history))
                if not math.isfinite(candidate):
                    failure = "nonfinite_prediction"
                elif not prediction_range_s[0] <= candidate <= prediction_range_s[1]:
                    failure = "out_of_range_prediction"
                else:
                    prediction = candidate
            last = history[-1] if history else None
            rows.append(
                PredictionRow(
                    query_id=query.query_id,
                    session_id=query.session_id,
                    reference_us=query.reference_us,
                    mode=mode,
                    eligible=query.eligible,
                    prediction_ttc_s=prediction,
                    failure=failure,
                    box_count=len(history),
                    last_box_capture_us=None if last is None else last.capture_us,
                    last_box_available_us=None if last is None else last.available_us,
                    last_box_effective_available_us=(
                        None if last is None else _effective_available_us(last, mode)
                    ),
                )
            )
    return rows


def _require_sha256(value: object, label: str) -> str:
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return text


def _canonical_sha256(document: Mapping[str, Any]) -> str:
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


def _validate_confirmatory_freeze(
    receipt: Mapping[str, Any],
    *,
    manifest_sha256: str | None = None,
    model_sha256: str | None = None,
    evaluator_sha256: str | None = None,
    policy_sha256: str | None = None,
) -> str:
    """Validate and canonically hash the independently approved v2 freeze receipt."""
    if (
        receipt.get("schema") != "phase_ttc_confirmatory_freeze_v1"
        or receipt.get("status") != "APPROVED"
    ):
        raise ValueError("confirmatory freeze receipt is not approved")
    approved_manifest = _require_sha256(
        receipt.get("approved_manifest_sha256"),
        "freeze_receipt.approved_manifest_sha256",
    )
    models = receipt.get("model_sha256s")
    if (
        not isinstance(models, list)
        or not models
        or any(not isinstance(value, str) for value in models)
    ):
        raise ValueError("freeze_receipt.model_sha256s must be a nonempty list")
    model_hashes = [
        _require_sha256(value, f"freeze_receipt.model_sha256s[{index}]")
        for index, value in enumerate(models)
    ]
    if len(set(model_hashes)) != len(model_hashes):
        raise ValueError("freeze_receipt.model_sha256s contains duplicates")
    detector = _require_sha256(receipt.get("detector_sha256"), "freeze_receipt.detector_sha256")
    tracker = _require_sha256(
        receipt.get("tracker_association_sha256"),
        "freeze_receipt.tracker_association_sha256",
    )
    evaluator = _require_sha256(receipt.get("evaluator_sha256"), "freeze_receipt.evaluator_sha256")
    policy = _require_sha256(receipt.get("policy_sha256"), "freeze_receipt.policy_sha256")
    # Reading the fields above is intentional: detector/tracker have no legacy v1
    # counterparts, so the freeze hash is what binds them to the prediction seal.
    _ = detector, tracker
    if manifest_sha256 is not None and approved_manifest != manifest_sha256:
        raise ValueError("freeze receipt approved manifest differs from prediction seal")
    if model_sha256 is not None and model_sha256 not in model_hashes:
        raise ValueError("prediction model is absent from freeze receipt")
    if evaluator_sha256 is not None and evaluator != evaluator_sha256:
        raise ValueError("freeze receipt evaluator differs from prediction seal")
    if policy_sha256 is not None and policy != policy_sha256:
        raise ValueError("freeze receipt policy differs from prediction seal")
    return _canonical_sha256(receipt)


def _validate_sealed_row_clock(row: Mapping[str, Any]) -> None:
    """Require the sealed effective clock to match its policy and precede the query."""
    count = int(row["box_count"])
    capture = row.get("last_box_capture_us")
    available = row.get("last_box_available_us")
    effective = row.get("last_box_effective_available_us")
    if count == 0:
        if any(value is not None for value in (capture, available, effective)):
            raise ValueError("empty history carries a last-box clock")
        return
    if count < 0 or any(value is None for value in (capture, available, effective)):
        raise ValueError("nonempty history lacks a last-box clock")
    capture_us, available_us, effective_us = int(capture), int(available), int(effective)
    mode = str(row["mode"])
    expected = (
        capture_us
        if mode == "supplied_immediate"
        else capture_us + 50_000
        if mode == "supplied_delayed_50ms"
        else available_us
    )
    if effective_us != expected or effective_us > int(row["reference_us"]):
        raise ValueError("effective availability clock violates the sealed box policy")


def seal_predictions(
    rows: Sequence[PredictionRow],
    *,
    manifest_sha256: str,
    model_sha256: str,
    evaluator_sha256: str,
    delay_policy_sha256: str,
    freeze_receipt: Mapping[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Serialize target-free rows and bind them to the frozen inference dependencies."""
    ordered = sorted(
        rows, key=lambda row: (row.session_id, row.reference_us, row.query_id, row.mode)
    )
    payload = json.dumps(
        {
            "schema": "phase_ttc_independent_predictions_v1",
            "rows": [asdict(row) for row in ordered],
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    manifest_digest = _require_sha256(manifest_sha256, "manifest_sha256")
    model_digest = _require_sha256(model_sha256, "model_sha256")
    evaluator_digest = _require_sha256(evaluator_sha256, "evaluator_sha256")
    policy_digest = _require_sha256(delay_policy_sha256, "delay_policy_sha256")
    receipt = {
        "schema": "phase_ttc_independent_prediction_seal_v1",
        "status": "COMPLETE",
        "sealed_utc": datetime.now(UTC).isoformat(),
        "prediction_sha256": hashlib.sha256(payload).hexdigest(),
        "manifest_sha256": manifest_digest,
        "model_sha256": model_digest,
        "evaluator_sha256": evaluator_digest,
        "delay_policy_sha256": policy_digest,
        "targets_read": False,
    }
    if freeze_receipt is not None:
        receipt["freeze_receipt_sha256"] = _validate_confirmatory_freeze(
            freeze_receipt,
            manifest_sha256=manifest_digest,
            model_sha256=model_digest,
            evaluator_sha256=evaluator_digest,
            policy_sha256=policy_digest,
        )
    return payload, receipt


def score_sealed(
    payload: bytes,
    seal_receipt: Mapping[str, Any],
    truths: Mapping[str, float],
    *,
    truth_file_sha256: str,
) -> dict[str, Any]:
    """Verify the target-blind dependency seal before scoring one pinned truth file."""
    if (
        seal_receipt.get("schema") != "phase_ttc_independent_prediction_seal_v1"
        or seal_receipt.get("status") != "COMPLETE"
    ):
        raise ValueError("prediction seal receipt is incomplete")
    if seal_receipt.get("targets_read") is not False:
        raise ValueError("prediction seal must be target-blind")
    try:
        sealed_utc = datetime.fromisoformat(str(seal_receipt["sealed_utc"]))
    except (KeyError, ValueError) as exc:
        raise ValueError("prediction seal lacks a valid sealed UTC clock") from exc
    if sealed_utc.utcoffset() != UTC.utcoffset(sealed_utc):
        raise ValueError("prediction seal lacks a valid sealed UTC clock")
    for field in (
        "prediction_sha256",
        "manifest_sha256",
        "model_sha256",
        "evaluator_sha256",
        "delay_policy_sha256",
    ):
        _require_sha256(seal_receipt.get(field), f"seal_receipt.{field}")
    expected_sha256 = str(seal_receipt["prediction_sha256"])
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("prediction seal does not match payload")
    truth_digest = _require_sha256(truth_file_sha256, "truth_file_sha256")
    document = json.loads(payload)
    if document.get("schema") != "phase_ttc_independent_predictions_v1":
        raise ValueError("unsupported prediction schema")
    raw_rows = document.get("rows")
    if not isinstance(raw_rows, list):
        raise ValueError("prediction rows are missing")

    by_mode: dict[str, dict[str, Mapping[str, Any]]] = {mode: {} for mode in BOX_MODES}
    eligible_ids: set[str] = set()
    for row in raw_rows:
        _validate_sealed_row_clock(row)
        mode = row["mode"]
        if mode not in by_mode:
            raise ValueError(f"unknown prediction mode: {mode}")
        query_id = row["query_id"]
        if query_id in by_mode[mode]:
            raise ValueError(f"duplicate prediction row for {query_id}/{mode}")
        by_mode[mode][query_id] = row
        if row["eligible"]:
            eligible_ids.add(query_id)

    populations = [set(by_mode[mode]) for mode in BOX_MODES]
    if any(population != populations[0] for population in populations[1:]):
        raise ValueError("all box modes must contain identical query populations")
    for query_id in populations[0]:
        identities = {
            (
                by_mode[mode][query_id]["session_id"],
                by_mode[mode][query_id]["reference_us"],
                by_mode[mode][query_id]["eligible"],
            )
            for mode in BOX_MODES
        }
        if len(identities) != 1:
            raise ValueError(f"query identity differs across box modes: {query_id}")

    truth_ids = {key for key, value in truths.items() if math.isfinite(float(value))}
    predicted_ids = {
        mode: {
            query_id
            for query_id, row in rows.items()
            if row["eligible"] and row["prediction_ttc_s"] is not None and query_id in truth_ids
        }
        for mode, rows in by_mode.items()
    }
    common = set.intersection(*(predicted_ids[mode] for mode in BOX_MODES)) if BOX_MODES else set()
    denominator = len(eligible_ids)
    modes: dict[str, Any] = {}
    for mode, rows in by_mode.items():
        failures = Counter(
            row["failure"]
            for row in rows.values()
            if row["eligible"] and row["failure"] is not None
        )
        rte = [
            100.0
            * abs(float(rows[query_id]["prediction_ttc_s"]) - float(truths[query_id]))
            / abs(float(truths[query_id]))
            for query_id in sorted(common)
            if float(truths[query_id]) != 0.0
        ]
        modes[mode] = {
            "coverage": len(predicted_ids[mode]) / denominator if denominator else math.nan,
            "predicted_queries": len(predicted_ids[mode]),
            "failures": dict(sorted(failures.items())),
            "common_support_rte": sum(rte) / len(rte) if rte else math.nan,
        }
    return {
        "schema": "phase_ttc_independent_results_v1",
        "prediction_sha256": expected_sha256,
        "prediction_seal": dict(seal_receipt),
        "truth_file_sha256": truth_digest,
        "eligible_queries": denominator,
        "common_support_queries": len(common),
        "modes": modes,
    }


def _confirmatory_prediction_index(
    payload: bytes, seal_receipt: Mapping[str, Any]
) -> tuple[str, dict[str, dict[str, Mapping[str, Any]]]]:
    """Reuse the v1 seal checks, then expose its validated three-mode row index."""
    score_sealed(payload, seal_receipt, {}, truth_file_sha256="0" * 64)
    document = json.loads(payload)
    by_mode: dict[str, dict[str, Mapping[str, Any]]] = {mode: {} for mode in BOX_MODES}
    for row in document["rows"]:
        by_mode[str(row["mode"])][str(row["query_id"])] = row
    return str(seal_receipt["prediction_sha256"]), by_mode


def _validate_confirmatory_rows(
    by_mode: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> None:
    """Reject ambiguous outcomes before any confirmatory metric is computed."""
    for mode, rows in by_mode.items():
        for query_id, row in rows.items():
            prediction = row.get("prediction_ttc_s")
            failure = row.get("failure")
            if prediction is None:
                if not isinstance(failure, str) or not failure.strip():
                    raise ValueError(
                        f"prediction row {query_id}/{mode} is absent without a failure reason"
                    )
            elif failure is not None:
                raise ValueError(
                    f"prediction row {query_id}/{mode} has both prediction and failure"
                )
            elif not math.isfinite(float(prediction)):
                raise ValueError(f"prediction row {query_id}/{mode} is nonfinite")


def _parse_confirmatory_truth(
    truth_payload: bytes,
    query_ids: set[str],
    by_mode: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Mapping[str, Any]]:
    """Validate the v2 truth population, eligibility, strata, and query identities."""
    try:
        document = json.loads(truth_payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("truth payload is not valid UTF-8 JSON") from exc
    if document.get("schema") != "phase_ttc_independent_truth_v2":
        raise ValueError("unsupported confirmatory truth schema")
    raw_rows = document.get("rows")
    if not isinstance(raw_rows, list):
        raise ValueError("confirmatory truth rows are missing")
    truths: dict[str, Mapping[str, Any]] = {}
    allowed_eligibility = {
        "regression_eligible",
        "censored_near_zero_speed",
        "truth_ineligible",
    }
    allowed_occlusion = {"occluded", "not_occluded", "unknown"}
    allowed_saturation = {"saturated", "not_saturated"}
    reference_mode = BOX_MODES[0]
    for row in raw_rows:
        if not isinstance(row, Mapping):
            raise ValueError("confirmatory truth row must be an object")
        query_id = str(row.get("query_id"))
        if query_id in truths:
            raise ValueError(f"duplicate confirmatory truth row: {query_id}")
        eligibility = str(row.get("eligibility"))
        if eligibility not in allowed_eligibility:
            raise ValueError(f"unknown truth eligibility: {eligibility}")
        if row.get("occlusion") not in allowed_occlusion:
            raise ValueError("truth row lacks a valid occlusion stratum")
        if row.get("saturation") not in allowed_saturation:
            raise ValueError("truth row lacks a valid saturation stratum")
        value = row.get("truth_ttc_s")
        if eligibility == "regression_eligible":
            if value is None or not math.isfinite(float(value)) or float(value) == 0.0:
                raise ValueError("regression-eligible truth must carry finite nonzero TTC")
        elif value is not None:
            raise ValueError(f"{eligibility} truth must not carry TTC")
        if query_id in query_ids:
            prediction_identity = by_mode[reference_mode][query_id]
            if str(row.get("session_id")) != str(prediction_identity["session_id"]):
                raise ValueError(f"truth session differs from prediction seal: {query_id}")
        truths[query_id] = row
    if set(truths) != query_ids:
        raise ValueError("confirmatory truth must cover the exact query population")
    return truths


def _session_macro(
    query_ids: set[str],
    rows: Mapping[str, Mapping[str, Any]],
    truths: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, float], float]:
    by_session: dict[str, list[float]] = {}
    for query_id in sorted(query_ids):
        truth = float(truths[query_id]["truth_ttc_s"])
        prediction = float(rows[query_id]["prediction_ttc_s"])
        rte = 100.0 * abs(prediction - truth) / abs(truth)
        by_session.setdefault(str(truths[query_id]["session_id"]), []).append(rte)
    session_rte = {
        session: float(sum(values) / len(values)) for session, values in sorted(by_session.items())
    }
    macro = float(sum(session_rte.values()) / len(session_rte)) if session_rte else math.nan
    return session_rte, macro


def _session_bootstrap(
    session_rte: Mapping[str, float], *, replicates: int, seed: int
) -> list[float]:
    if replicates < 1:
        raise ValueError("bootstrap_replicates must be positive")
    values = np.asarray(list(session_rte.values()), dtype=np.float64)
    if not len(values):
        return [math.nan, math.nan]
    draws = np.random.default_rng(seed).integers(0, len(values), (replicates, len(values)))
    distribution = values[draws].mean(axis=1)
    return [float(value) for value in np.quantile(distribution, [0.025, 0.975])]


def _stratum_session_macros(
    common: set[str],
    rows: Mapping[str, Mapping[str, Any]],
    truths: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    output: dict[str, dict[str, dict[str, Any]]] = {}
    for field, values in (
        ("occlusion", ("occluded", "not_occluded", "unknown")),
        ("saturation", ("saturated", "not_saturated")),
    ):
        output[field] = {}
        for value in values:
            selected = {query_id for query_id in common if truths[query_id][field] == value}
            session_rte, macro = _session_macro(selected, rows, truths)
            output[field][value] = {
                "queries": len(selected),
                "sessions": len(session_rte),
                "macro_session_rte": macro,
            }
    return output


def score_sealed_confirmatory(
    payload: bytes,
    seal_receipt: Mapping[str, Any],
    truth_payload: bytes,
    *,
    expected_freeze_receipt: Mapping[str, Any],
    bootstrap_replicates: int = 10_000,
    bootstrap_seed: int = 20261128,
) -> dict[str, Any]:
    """Score the v2 confirmatory scope using real truth bytes and session-level inference.

    This route intentionally does not accept a caller-declared truth digest. Coverage is
    target-independent; regression eligibility and near-zero-speed censoring come from the
    exact truth payload and are reported separately.
    """
    freeze_sha256 = _validate_confirmatory_freeze(
        expected_freeze_receipt,
        manifest_sha256=_require_sha256(
            seal_receipt.get("manifest_sha256"), "seal_receipt.manifest_sha256"
        ),
        model_sha256=_require_sha256(seal_receipt.get("model_sha256"), "seal_receipt.model_sha256"),
        evaluator_sha256=_require_sha256(
            seal_receipt.get("evaluator_sha256"), "seal_receipt.evaluator_sha256"
        ),
        policy_sha256=_require_sha256(
            seal_receipt.get("delay_policy_sha256"),
            "seal_receipt.delay_policy_sha256",
        ),
    )
    sealed_freeze_sha256 = _require_sha256(
        seal_receipt.get("freeze_receipt_sha256"),
        "seal_receipt.freeze_receipt_sha256",
    )
    if freeze_sha256 != sealed_freeze_sha256:
        raise ValueError("expected freeze receipt does not match prediction seal")
    prediction_sha256, by_mode = _confirmatory_prediction_index(payload, seal_receipt)
    _validate_confirmatory_rows(by_mode)
    query_ids = set(by_mode[BOX_MODES[0]])
    truths = _parse_confirmatory_truth(truth_payload, query_ids, by_mode)
    operationally_eligible = {
        query_id for query_id in query_ids if bool(by_mode[BOX_MODES[0]][query_id]["eligible"])
    }
    regression_eligible = {
        query_id
        for query_id in operationally_eligible
        if truths[query_id]["eligibility"] == "regression_eligible"
    }
    censored = {
        query_id
        for query_id in operationally_eligible
        if truths[query_id]["eligibility"] == "censored_near_zero_speed"
    }
    truth_categories = (
        "regression_eligible",
        "censored_near_zero_speed",
        "truth_ineligible",
    )
    truth_counts = Counter(str(truths[query_id]["eligibility"]) for query_id in query_ids)
    operationally_ineligible = query_ids - operationally_eligible
    emitted = {
        mode: {
            query_id
            for query_id in operationally_eligible
            if by_mode[mode][query_id]["prediction_ttc_s"] is not None
        }
        for mode in BOX_MODES
    }
    common = regression_eligible.intersection(*(emitted[mode] for mode in BOX_MODES))
    modes: dict[str, Any] = {}
    for mode in BOX_MODES:
        rows = by_mode[mode]
        regression_emitted = regression_eligible & emitted[mode]
        failures = Counter(
            rows[query_id]["failure"]
            for query_id in operationally_eligible
            if rows[query_id]["failure"] is not None
        )
        session_rte, macro = _session_macro(common, rows, truths)
        modes[mode] = {
            "coverage": {
                "denominator": len(operationally_eligible),
                "emitted_queries": len(emitted[mode]),
                "rate": (
                    len(emitted[mode]) / len(operationally_eligible)
                    if operationally_eligible
                    else math.nan
                ),
            },
            "regression": {
                "eligible_queries": len(regression_eligible),
                "emitted_queries": len(regression_emitted),
                "coverage": (
                    len(regression_emitted) / len(regression_eligible)
                    if regression_eligible
                    else math.nan
                ),
                "common_support_queries": len(common),
                "session_rte": session_rte,
                "macro_session_rte": macro,
                "ci95": _session_bootstrap(
                    session_rte, replicates=bootstrap_replicates, seed=bootstrap_seed
                ),
                "bootstrap_unit": "session",
                "bootstrap_replicates": bootstrap_replicates,
                "bootstrap_seed": bootstrap_seed,
                "strata": _stratum_session_macros(common, rows, truths),
            },
            "failures": dict(sorted(failures.items())),
        }
    operational_by_truth = {
        label: {
            category: sum(
                1 for query_id in population_ids if truths[query_id]["eligibility"] == category
            )
            for category in truth_categories
        }
        for label, population_ids in (
            ("eligible", operationally_eligible),
            ("ineligible", operationally_ineligible),
        )
    }
    if sum(truth_counts.values()) != len(query_ids) or sum(
        sum(counts.values()) for counts in operational_by_truth.values()
    ) != len(query_ids):
        raise ValueError("truth and operational denominators do not reconcile")
    population = {
        "offered_queries": len(query_ids),
        "operationally_eligible_queries": len(operationally_eligible),
        "operationally_ineligible_queries": len(operationally_ineligible),
        "regression_eligible_queries": truth_counts["regression_eligible"],
        "censored_queries": truth_counts["censored_near_zero_speed"],
        "truth_ineligible_queries": truth_counts["truth_ineligible"],
        "operational_regression_eligible_queries": len(regression_eligible),
        "operational_censored_queries": len(censored),
        "operational": {
            "eligible": len(operationally_eligible),
            "ineligible": len(operationally_ineligible),
        },
        "truth": {category: truth_counts[category] for category in truth_categories},
        "operational_by_truth": operational_by_truth,
        "occlusion": dict(
            sorted(Counter(str(row["occlusion"]) for row in truths.values()).items())
        ),
        "saturation": dict(
            sorted(Counter(str(row["saturation"]) for row in truths.values()).items())
        ),
    }
    return {
        "schema": "phase_ttc_independent_results_v2",
        "scope": "confirmatory_session_macro_rte",
        "prediction_sha256": prediction_sha256,
        "prediction_seal": dict(seal_receipt),
        "freeze_receipt_sha256": freeze_sha256,
        "truth_payload_sha256": hashlib.sha256(truth_payload).hexdigest(),
        "population": population,
        "common_regression_support_queries": len(common),
        "modes": modes,
    }


__all__ = [
    "BOX_MODES",
    "BoxObservation",
    "PredictionRow",
    "Query",
    "available_history",
    "run_predictions",
    "score_sealed",
    "score_sealed_confirmatory",
    "seal_predictions",
]
