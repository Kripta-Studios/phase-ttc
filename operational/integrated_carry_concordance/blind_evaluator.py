"""Blind contract and one-shot scorer for integrated carry/concordance replay.

The prediction process consumes only a frozen, target-free population manifest.  A
separate scoring process may join the sealed rows to reference TTC after verifying
all dependency hashes.  This module intentionally has no dataset-specific loader.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA_MANIFEST = "phase_ttc_integrated_carry_concordance_cohort_v1"
SCHEMA_PREDICTIONS = "phase_ttc_integrated_carry_concordance_predictions_v1"
SCHEMA_SEAL = "phase_ttc_integrated_carry_concordance_prediction_seal_v1"
SCHEMA_TRUTHS = "phase_ttc_integrated_carry_concordance_truth_v1"
SCHEMA_RESULTS = "phase_ttc_integrated_carry_concordance_results_v1"

TARGET_TOKENS = ("target", "truth", "label", "annotation", "gt_ttc")
ROW_KEYS = {
    "cohort_id",
    "acquisition_group_id",
    "sequence_id",
    "query_id",
    "query_timestamp_us",
    "sensor_frame_timestamp_us",
    "query_clock_domain",
    "sensor_clock_domain",
    "sensor_timestamp_is_registered_to_query_clock",
    "clock_registration_sha256",
    "camera_id",
    "coordinate_frame_id",
    "image_width_px",
    "image_height_px",
    "pixel_coordinate_convention",
    "rgb_source_id",
    "rgb_sha256",
    "event_source_id",
    "event_sha256",
    "calibration_source_id",
    "calibration_sha256",
}
ANCESTRY_ROLES = {
    "detector",
    "tracker",
    "learned_rgb",
    "ttc_teacher",
    "ssl_pretraining",
    "normalizer",
    "calibration",
}
PREDICTION_ROW_KEYS = {
    "cohort_id",
    "acquisition_group_id",
    "sequence_id",
    "query_id",
    "query_timestamp_us",
    "capture_us",
    "available_us",
    "track_id",
    "carried_box_xyxy",
    "concordance_features",
    "concordance_decision",
    "control_ttc_s",
    "candidate_ttc_s",
    "failure",
}


def canonical_bytes(value: object) -> bytes:
    """Return the single canonical serialization used for all seals."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def canonical_sha256(value: object) -> str:
    """Hash a canonical JSON document."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _sha(value: object, label: str) -> str:
    text = str(value)
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return text


def _object(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    return value


def _key(row: Mapping[str, Any]) -> tuple[str, str, str]:
    return str(row["cohort_id"]), str(row["sequence_id"]), str(row["query_id"])


def _target_like_key(value: object) -> str | None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).lower()
            if any(token in normalized for token in TARGET_TOKENS):
                return str(key)
            nested = _target_like_key(child)
            if nested is not None:
                return nested
    elif isinstance(value, list):
        for child in value:
            nested = _target_like_key(child)
            if nested is not None:
                return nested
    return None


def validate_manifest(document: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a genuinely reserved, target-free cohort before any prediction."""
    if document.get("schema") != SCHEMA_MANIFEST:
        raise ValueError("unsupported integrated cohort schema")
    if document.get("status") != "RESERVED_TARGET_BLIND":
        raise ValueError("cohort is not reserved target-blind")
    _sha(document.get("protocol_sha256"), "protocol_sha256")
    ancestry = _object(document.get("exposure_audit"), "exposure_audit")
    if ancestry.get("detector_and_rgb_ancestry_enumerated") is not True:
        raise ValueError("detector/RGB ancestry is not enumerated")
    artifacts = ancestry.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("exposure audit lacks ancestry artifacts")
    ancestry_roles: set[str] = set()
    training_groups: set[str] = set()
    for index, raw_artifact in enumerate(artifacts):
        artifact = _object(raw_artifact, f"exposure_audit.artifacts[{index}]")
        role = str(artifact.get("role", ""))
        if role in ancestry_roles:
            raise ValueError(f"duplicate ancestry role: {role}")
        ancestry_roles.add(role)
        _sha(artifact.get("sha256"), f"ancestry artifact {role}")
        artifact_groups = artifact.get("training_acquisition_group_ids")
        if not isinstance(artifact_groups, list) or not all(
            isinstance(value, str) and value for value in artifact_groups
        ):
            raise ValueError(f"ancestry artifact {role} lacks training acquisition groups")
        provenance_kind = artifact.get("provenance_kind")
        if provenance_kind not in {"trained", "deterministic_untrained"}:
            raise ValueError(f"ancestry artifact {role} has unknown provenance kind")
        if provenance_kind == "trained" and not artifact_groups:
            raise ValueError(f"trained ancestry artifact {role} has no training groups")
        training_groups.update(artifact_groups)
    if ancestry_roles != ANCESTRY_ROLES:
        raise ValueError("exposure audit does not enumerate every frozen ancestry role")
    excluded = ancestry.get("excluded_acquisition_group_ids")
    if not isinstance(excluded, list) or not all(isinstance(value, str) for value in excluded):
        raise ValueError("exposure audit lacks excluded acquisition groups")
    excluded_groups = set(excluded)
    if not training_groups.issubset(excluded_groups):
        raise ValueError("ancestry training groups are absent from the exclusion set")
    rows = document.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("reserved cohort requires rows")
    if _target_like_key(document) is not None:
        raise ValueError("target-like field is forbidden in the prediction manifest")
    seen: set[tuple[str, str, str]] = set()
    groups: set[str] = set()
    for index, raw in enumerate(rows):
        row = _object(raw, f"rows[{index}]")
        if set(row) != ROW_KEYS:
            raise ValueError(f"rows[{index}] does not match the frozen field set")
        key = _key(row)
        if not all(key) or key in seen:
            raise ValueError(f"duplicate or empty query identity: {key}")
        seen.add(key)
        group = str(row["acquisition_group_id"])
        if not group or group in excluded_groups or group in training_groups:
            raise ValueError(f"exposed acquisition group entered cohort: {group}")
        groups.add(group)
        if int(row["sensor_frame_timestamp_us"]) > int(row["query_timestamp_us"]):
            raise ValueError("future RGB frame entered a causal query")
        if not str(row["query_clock_domain"]) or not str(row["sensor_clock_domain"]):
            raise ValueError("clock domains are required")
        if (
            row["sensor_timestamp_is_registered_to_query_clock"] is not True
            or row["sensor_clock_domain"] != row["query_clock_domain"]
        ):
            raise ValueError("sensor timestamp is not mapped into the query comparison clock")
        if not str(row["camera_id"]) or not str(row["coordinate_frame_id"]):
            raise ValueError("camera and coordinate-frame identities are required")
        if int(row["image_width_px"]) <= 0 or int(row["image_height_px"]) <= 0:
            raise ValueError("positive image dimensions are required")
        if row["pixel_coordinate_convention"] != "xyxy_half_open_pixels":
            raise ValueError("unsupported pixel-coordinate convention")
        for field in (
            "clock_registration_sha256",
            "rgb_sha256",
            "event_sha256",
            "calibration_sha256",
        ):
            _sha(row[field], f"rows[{index}].{field}")
    minimum = int(document.get("minimum_independent_groups", 0))
    if minimum < 1 or len(groups) < minimum:
        raise ValueError("cohort does not meet the frozen independent-group floor")
    return dict(document)


def seal_predictions(
    manifest: Mapping[str, Any],
    prediction_rows: Sequence[Mapping[str, Any]],
    *,
    producer_sha256: str,
    evaluator_sha256: str,
) -> tuple[bytes, dict[str, Any]]:
    """Validate and seal bridge output while references are unavailable."""
    validated = validate_manifest(manifest)
    manifest_rows = {_key(_object(row, "manifest row")): row for row in validated["rows"]}
    emitted: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for index, raw in enumerate(prediction_rows):
        row = _object(raw, f"prediction_rows[{index}]")
        if set(row) != PREDICTION_ROW_KEYS:
            raise ValueError(f"prediction_rows[{index}] does not match the frozen field set")
        if _target_like_key(row) is not None:
            raise ValueError("target-like field entered bridge output")
        key = _key(row)
        if key not in manifest_rows or key in emitted:
            raise ValueError(f"unknown or duplicate bridge identity: {key}")
        source = manifest_rows[key]
        if (
            str(row["acquisition_group_id"]) != str(source["acquisition_group_id"])
            or int(row["query_timestamp_us"]) != int(source["query_timestamp_us"])
        ):
            raise ValueError("bridge identity metadata differs from frozen manifest")
        capture, available, query = (
            int(row["capture_us"]),
            int(row["available_us"]),
            int(row["query_timestamp_us"]),
        )
        sensor_frame = int(source["sensor_frame_timestamp_us"])
        if sensor_frame > capture or capture > available or available > query:
            raise ValueError("bridge output violates causal clocks")
        box = row["carried_box_xyxy"]
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(math.isfinite(float(x)) for x in box)
        ):
            raise ValueError("carried_box_xyxy must contain four finite values")
        x0, y0, x1, y1 = map(float, box)
        width, height = int(source["image_width_px"]), int(source["image_height_px"])
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("carried box is degenerate or outside the frozen image geometry")
        features = row["concordance_features"]
        if not isinstance(features, list) or not features or not all(
            math.isfinite(float(x)) for x in features
        ):
            raise ValueError("concordance_features must be a nonempty finite vector")
        failure = row["failure"]
        values = (row["control_ttc_s"], row["candidate_ttc_s"])
        if failure is None:
            if any(value is None or not math.isfinite(float(value)) for value in values):
                raise ValueError("successful bridge row requires two finite TTC values")
        elif (
            not isinstance(failure, str)
            or not failure
            or any(value is not None for value in values)
        ):
            raise ValueError("failed bridge row requires a reason and null TTC values")
        emitted[key] = row
    if set(emitted) != set(manifest_rows):
        raise ValueError("bridge output is not cohort-complete")
    payload_document = {
        "schema": SCHEMA_PREDICTIONS,
        "status": "SEALED_TARGET_BLIND",
        "manifest_sha256": canonical_sha256(validated),
        "protocol_sha256": validated["protocol_sha256"],
        "producer_sha256": _sha(producer_sha256, "producer_sha256"),
        "evaluator_sha256": _sha(evaluator_sha256, "evaluator_sha256"),
        "targets_accessed": False,
        "rows": [emitted[key] for key in sorted(emitted)],
    }
    payload = canonical_bytes(payload_document)
    seal = {
        "schema": SCHEMA_SEAL,
        "status": "COMPLETE",
        "prediction_sha256": hashlib.sha256(payload).hexdigest(),
        "manifest_sha256": payload_document["manifest_sha256"],
        "protocol_sha256": payload_document["protocol_sha256"],
        "producer_sha256": payload_document["producer_sha256"],
        "evaluator_sha256": payload_document["evaluator_sha256"],
        "targets_accessed": False,
    }
    return payload, seal


def _macro(values: Mapping[str, list[float]]) -> float:
    return float(np.mean([np.mean(items) for items in values.values()]))


def score_sealed(
    payload: bytes,
    seal: Mapping[str, Any],
    truths: Mapping[str, Any],
    *,
    bootstrap_seed: int = 20261129,
    bootstrap_replicates: int = 10_000,
) -> dict[str, Any]:
    """Verify the blind seal, join truth once, and score independent groups."""
    if seal.get("schema") != SCHEMA_SEAL or seal.get("status") != "COMPLETE":
        raise ValueError("prediction seal is incomplete")
    if seal.get("targets_accessed") is not False:
        raise ValueError("prediction process was not target-blind")
    if hashlib.sha256(payload).hexdigest() != _sha(
        seal.get("prediction_sha256"), "prediction_sha256"
    ):
        raise ValueError("prediction payload seal mismatch")
    document = json.loads(payload)
    if (
        document.get("schema") != SCHEMA_PREDICTIONS
        or document.get("targets_accessed") is not False
    ):
        raise ValueError("unsupported or nonblind prediction payload")
    for field in ("manifest_sha256", "protocol_sha256", "producer_sha256", "evaluator_sha256"):
        if document.get(field) != seal.get(field):
            raise ValueError(f"sealed dependency mismatch: {field}")
    if truths.get("schema") != SCHEMA_TRUTHS:
        raise ValueError("unsupported truth schema")
    raw_truth_rows = truths.get("rows")
    if not isinstance(raw_truth_rows, list):
        raise ValueError("truth rows are missing")
    truth_by_key: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for raw in raw_truth_rows:
        row = _object(raw, "truth row")
        if set(row) != {
            "cohort_id", "acquisition_group_id", "sequence_id", "query_id", "truth_ttc_s"
        }:
            raise ValueError("truth row does not match the frozen field set")
        key = _key(row)
        truth_value = float(row["truth_ttc_s"])
        if key in truth_by_key or not math.isfinite(truth_value) or truth_value <= 0:
            raise ValueError("duplicate, nonfinite or nonpositive truth row")
        truth_by_key[key] = row
    predictions = {_key(_object(row, "prediction row")): row for row in document["rows"]}
    if set(predictions) != set(truth_by_key):
        raise ValueError("truth and prediction populations differ")

    control: defaultdict[str, list[float]] = defaultdict(list)
    candidate: defaultdict[str, list[float]] = defaultdict(list)
    relative_control: defaultdict[str, list[float]] = defaultdict(list)
    relative_candidate: defaultdict[str, list[float]] = defaultdict(list)
    failures = 0
    for key in sorted(predictions):
        prediction, truth_row = predictions[key], truth_by_key[key]
        if str(prediction["acquisition_group_id"]) != str(truth_row["acquisition_group_id"]):
            raise ValueError("truth acquisition group differs from frozen prediction")
        if prediction["failure"] is not None:
            failures += 1
            continue
        truth = float(truth_row["truth_ttc_s"])
        group = str(truth_row["acquisition_group_id"])
        control_error = abs(float(prediction["control_ttc_s"]) - truth)
        candidate_error = abs(float(prediction["candidate_ttc_s"]) - truth)
        control[group].append(control_error)
        candidate[group].append(candidate_error)
        denominator = max(abs(truth), 1e-6)
        relative_control[group].append(100.0 * control_error / denominator)
        relative_candidate[group].append(100.0 * candidate_error / denominator)
    if set(control) != set(candidate) or not control:
        raise ValueError("no independent group has common scored support")
    groups = sorted(control)
    deltas = np.array(
        [np.mean(relative_candidate[g]) - np.mean(relative_control[g]) for g in groups], dtype=float
    )
    confidence_interval: list[float] | None = None
    if len(groups) >= 2:
        rng = np.random.default_rng(bootstrap_seed)
        draws = rng.integers(0, len(groups), size=(bootstrap_replicates, len(groups)))
        boot = np.mean(deltas[draws], axis=1)
        confidence_interval = [
            float(np.quantile(boot, 0.025)),
            float(np.quantile(boot, 0.975)),
        ]
    inferential = len(groups) >= 2
    return {
        "schema": SCHEMA_RESULTS,
        "status": "COMPLETE_ONE_SHOT" if inferential else "COMPLETE_DESCRIPTIVE_PILOT",
        "scope": (
            "independent_acquisition_group_macro_common_support"
            if inferential
            else "single_independent_group_descriptive_only_no_population_inference"
        ),
        "prediction_sha256": seal["prediction_sha256"],
        "truth_sha256": canonical_sha256(truths),
        "population": {
            "offered": len(predictions),
            "scored_common_support": sum(map(len, control.values())),
            "explicit_failures": failures,
            "independent_groups_scored": len(groups),
        },
        "control": {
            "macro_mae_s": _macro(control),
            "macro_relative_absolute_error_pct": _macro(relative_control),
        },
        "candidate": {
            "macro_mae_s": _macro(candidate),
            "macro_relative_absolute_error_pct": _macro(relative_candidate),
        },
        "candidate_minus_control_relative_error_points": {
            "estimate": float(np.mean(deltas)),
            "ci95_group_bootstrap": confidence_interval,
            "seed": bootstrap_seed if inferential else None,
            "replicates": bootstrap_replicates if inferential else 0,
        },
    }


def read_json(path: str | Path) -> dict[str, Any]:
    """Read one JSON object."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain an object")
    return value


__all__ = [
    "PREDICTION_ROW_KEYS",
    "ROW_KEYS",
    "canonical_sha256",
    "score_sealed",
    "seal_predictions",
    "validate_manifest",
]
