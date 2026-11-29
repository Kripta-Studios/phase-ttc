"""Post-seal scoring of the exposed live 226/264 integration-QA panels.

This scorer is deliberately separate from :mod:`blind_evaluator`.  It opens only
the already exposed development references after verifying the live prediction seal;
its output is not an independent, reserved, confirmatory or model-selection result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from operational import per_object_events as pilot
from operational.detector.track_followup.run import _matched_predictions
from operational.phase_geometry.metrics import summarize

ARMS = {
    "GEO_LEARNED": "original_geo_learned_ttc_s",
    "RGB_DETECTOR_CONTROL": "control_ttc_s",
    "BOOST": "boost_ttc_s",
    "CARRY_CONCORDANCE": "candidate_ttc_s",
}
SEED = 20261129
REPLICATES = 10_000


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"prediction line {line_number} is not an object")
        rows.append(value)
    if not rows:
        raise ValueError("prediction JSONL is empty")
    return rows


def _metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    finite = np.isfinite(truth) & np.isfinite(prediction)
    if not finite.any():
        return {"support": 0, "mae_s": None, "overall_MiD": None}
    target, value = truth[finite], prediction[finite]
    mid = summarize(target, value)
    overall = float(mid["overall_MiD"])
    return {
        "support": int(len(target)),
        "mae_s": float(np.mean(np.abs(value - target))),
        "overall_MiD": overall if math.isfinite(overall) else None,
        "invalid_MiD": int(mid["invalid_mid"]),
        "MiD_band_support": {band: int(mid[f"n_{band}"]) for band in ("c", "s", "l", "n")},
    }


def _cluster_bootstrap(
    truth: np.ndarray,
    prediction: np.ndarray,
    sequence: np.ndarray,
) -> dict[str, Any]:
    groups = np.unique(sequence.astype(str))
    rng = np.random.default_rng(SEED)
    mae = np.full(REPLICATES, np.nan)
    mid = np.full(REPLICATES, np.nan)
    for draw in range(REPLICATES):
        selected = rng.choice(groups, len(groups), replace=True)
        indices = np.concatenate([np.flatnonzero(sequence == group) for group in selected])
        values = _metrics(truth[indices], prediction[indices])
        mae[draw] = float(values["mae_s"])
        if values["overall_MiD"] is not None:
            mid[draw] = float(values["overall_MiD"])
    finite_mid = mid[np.isfinite(mid)]
    return {
        "unit": "whole_sequence",
        "seed": SEED,
        "replicates": REPLICATES,
        "mae_ci95_s": np.quantile(mae[np.isfinite(mae)], [0.025, 0.975]).tolist(),
        "overall_MiD_ci95": (
            np.quantile(finite_mid, [0.025, 0.975]).tolist() if len(finite_mid) else None
        ),
        "undefined_MiD_replicates": int((~np.isfinite(mid)).sum()),
    }


def _paired_bootstrap(
    truth: np.ndarray,
    candidate: np.ndarray,
    control: np.ndarray,
    sequence: np.ndarray,
) -> dict[str, Any]:
    groups = np.unique(sequence.astype(str))
    rng = np.random.default_rng(SEED)
    mae_delta = np.full(REPLICATES, np.nan)
    mid_delta = np.full(REPLICATES, np.nan)
    for draw in range(REPLICATES):
        selected = rng.choice(groups, len(groups), replace=True)
        indices = np.concatenate([np.flatnonzero(sequence == group) for group in selected])
        candidate_metrics = _metrics(truth[indices], candidate[indices])
        control_metrics = _metrics(truth[indices], control[indices])
        mae_delta[draw] = float(candidate_metrics["mae_s"]) - float(control_metrics["mae_s"])
        if (
            candidate_metrics["overall_MiD"] is not None
            and control_metrics["overall_MiD"] is not None
        ):
            mid_delta[draw] = float(candidate_metrics["overall_MiD"]) - float(
                control_metrics["overall_MiD"]
            )
    finite_mid = mid_delta[np.isfinite(mid_delta)]
    return {
        "unit": "whole_sequence",
        "seed": SEED,
        "replicates": REPLICATES,
        "candidate_minus_control_mae_ci95_s": np.quantile(
            mae_delta[np.isfinite(mae_delta)], [0.025, 0.975]
        ).tolist(),
        "candidate_minus_control_overall_MiD_ci95": (
            np.quantile(finite_mid, [0.025, 0.975]).tolist() if len(finite_mid) else None
        ),
        "undefined_MiD_replicates": int((~np.isfinite(mid_delta)).sum()),
    }


def _prediction_frames(
    rows: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any]
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    manifest_rows = manifest.get("rows")
    if not isinstance(manifest_rows, list):
        raise ValueError("live manifest rows are missing")
    anchors = {
        (str(row["sequence_id"]), str(row["query_id"])): int(row["query_timestamp_us"])
        for row in manifest_rows
    }
    frames: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seen: set[tuple[str, str]] = set()
    for row in rows:
        sequence, query_id = str(row["sequence_id"]), str(row["query_id"])
        identity = sequence, query_id
        if identity in seen or identity not in anchors:
            raise ValueError(f"duplicate or unknown live identity: {identity}")
        seen.add(identity)
        values: dict[str, float | None] = {}
        for name, field in ARMS.items():
            raw = row[field]
            value = None if raw is None else float(raw)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"nonfinite live TTC: {identity}/{name}")
            values[name] = value
        frames[sequence][str(anchors[identity])].append(
            {
                "id": str(row["track_id"]),
                "box": list(map(float, row["carried_box_xyxy"])),
                "ttc": values,
                "query_id": query_id,
                "concordance_activated": bool(row["concordance_activated"]),
            }
        )
    if len(seen) != len(anchors):
        raise ValueError("live prediction rows are not manifest-complete")
    return {sequence: dict(ticks) for sequence, ticks in frames.items()}


def score(
    *,
    predictions_path: Path,
    seal_path: Path,
    manifest_path: Path,
    tokens_path: Path,
    garl_root: Path,
    output: Path,
) -> dict[str, Any]:
    """Verify the blind live seal, then score one exposed development panel."""
    seal = _read_json(seal_path)
    if (
        seal.get("schema") != "phase_ttc_live_integrated_carry_concordance_receipt_v1"
        or seal.get("status") != "BLIND_COMPLETE"
        or seal.get("labels_opened") is not False
        or seal.get("scoring_performed") is not False
    ):
        raise ValueError("live prediction receipt is not blind-complete")
    if seal.get("predictions_sha256") != _sha256(predictions_path):
        raise ValueError("live prediction seal mismatch")
    if seal.get("manifest_sha256") != _sha256(manifest_path):
        raise ValueError("live manifest seal mismatch")
    rows = _read_jsonl(predictions_path)
    manifest = _read_json(manifest_path)
    frames = _prediction_frames(rows, manifest)
    tokens = _read_json(tokens_path)
    schedule = {sequence: values[8:] for sequence, values in tokens["calendar"].items()}
    expected_ticks = {
        sequence: {str(int(value[0])) for value in values} for sequence, values in schedule.items()
    }
    if set(frames) != set(expected_ticks) or any(
        set(frames[sequence]) != ticks for sequence, ticks in expected_ticks.items()
    ):
        raise ValueError("live prediction calendar differs from frozen panel")

    # This is the only reference-opening line.  It follows all seal/population checks.
    truth = pilot.references(garl_root, schedule)
    offered = sum(len(values) for ticks in truth.values() for values in ticks.values())
    matches = _matched_predictions(frames, truth, 0.5)
    records: list[dict[str, Any]] = []
    for key, (prediction, target) in matches.items():
        values = prediction["ttc"]
        records.append(
            {
                "sequence_id": key[0],
                "target": float(target),
                **{
                    name: np.nan if values[name] is None else float(values[name])
                    for name in ARMS
                },
            }
        )
    if not records:
        raise ValueError("live panel has no localized common support")
    sequence = np.asarray([row["sequence_id"] for row in records])
    target = np.asarray([row["target"] for row in records], np.float64)
    arms: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    for name in ARMS:
        prediction = np.asarray([row[name] for row in records], np.float64)
        arrays[name] = prediction
        arms[name] = {
            "coverage": {
                "offered_objects": offered,
                "localized_same_box_support": len(records),
                "valid_ttc": int(np.isfinite(prediction).sum()),
                "localization_failures": offered - len(records),
                "ttc_failures_on_localized": int((~np.isfinite(prediction)).sum()),
            },
            "metrics": _metrics(target, prediction),
            "sequence_bootstrap": _cluster_bootstrap(target, prediction, sequence),
        }
    comparisons: dict[str, Any] = {}
    pairs = (
        ("GEO_LEARNED", "RGB_DETECTOR_CONTROL"),
        ("BOOST", "RGB_DETECTOR_CONTROL"),
        ("CARRY_CONCORDANCE", "RGB_DETECTOR_CONTROL"),
        ("CARRY_CONCORDANCE", "GEO_LEARNED"),
    )
    for candidate_name, control_name in pairs:
        candidate, control = arrays[candidate_name], arrays[control_name]
        common = np.isfinite(target) & np.isfinite(candidate) & np.isfinite(control)
        candidate_metrics = _metrics(target[common], candidate[common])
        control_metrics = _metrics(target[common], control[common])
        comparison_name = f"{candidate_name}_vs_{control_name}"
        if not common.any():
            comparisons[comparison_name] = {
                "common_support": 0,
                "candidate_minus_control_mae_s": None,
                "candidate_minus_control_overall_MiD": None,
                "sequence_bootstrap": None,
            }
            continue
        comparisons[comparison_name] = {
            "common_support": int(common.sum()),
            "candidate_minus_control_mae_s": float(candidate_metrics["mae_s"])
            - float(control_metrics["mae_s"]),
            "candidate_minus_control_overall_MiD": (
                None
                if candidate_metrics["overall_MiD"] is None
                or control_metrics["overall_MiD"] is None
                else float(candidate_metrics["overall_MiD"])
                - float(control_metrics["overall_MiD"])
            ),
            "sequence_bootstrap": _paired_bootstrap(
                target[common], candidate[common], control[common], sequence[common]
            ),
        }
    activated = sum(bool(row["concordance_activated"]) for row in rows)
    result = {
        "schema": "phase_ttc_live_integrated_carry_concordance_development_score_v1",
        "status": "COMPLETE_EXPOSED_DEVELOPMENT_QA",
        "panel": seal.get("panel"),
        "scope": "same-carried-track-box common-support development replay",
        "claim_boundary": (
            "historically exposed dev20 only; not independent, reserved, confirmatory, "
            "Test12, model selection or SOTA evidence"
        ),
        "population": {
            "sequences": len(schedule),
            "offered_objects": offered,
            "manifest_rows": len(rows),
            "localized_common_support": len(records),
            "concordance_activated_rows": activated,
        },
        "arms": arms,
        "comparisons": comparisons,
        "lineage": {
            "predictions_sha256": _sha256(predictions_path),
            "seal_sha256": _sha256(seal_path),
            "manifest_sha256": _sha256(manifest_path),
            "tokens_sha256": _sha256(tokens_path),
            "scorer_sha256": _sha256(Path(__file__)),
        },
        "references_opened_only_after_prediction_seal_verification": True,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--seal", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--garl-root", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = score(
        predictions_path=args.predictions,
        seal_path=args.seal,
        manifest_path=args.manifest,
        tokens_path=args.tokens,
        garl_root=args.garl_root,
        output=args.output,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
