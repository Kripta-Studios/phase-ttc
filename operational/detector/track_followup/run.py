"""Replay, seal and score the persistent tracker on frozen WP7 detector proposals."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from e_jepa_ttc.detection.causal_tracker import DetectionObservation, box_iou
from operational.detector.run_motion import (
    ARCHIVED_PILOT,
    ARCHIVED_PILOT_SEAL,
    ARMS,
    _sequence_counts,
    paired_sequence_bootstrap,
)
from operational.detector.track_followup.tracker import PersistentCausalTracker

ReferenceT = TypeVar("ReferenceT")
ROOT = Path(__file__).resolve().parents[3]
PROTOCOL = ROOT / "docs/sota_20261121/detector/track_followup/PROTOCOL.md"
DESIGN = ROOT / "docs/sota_20261121/detector/track_followup/DESIGN.md"
TOKENS = ROOT / "artifacts/sota_20261121/detector/learned_control/tokens.json"
INFERENCE = ROOT / "artifacts/sota_20261121/detector/learned_control/inference.json"
ORIGINAL_PREDICTIONS = ROOT / "artifacts/sota_20261121/detector/learned_control/predictions.json"
ORIGINAL_SEAL = ROOT / "artifacts/sota_20261121/detector/learned_control/seal.json"
TRACKER_CONFIG: dict[str, Any] = {
    "confirm_hits": 2,
    "lost_ttl_frames": 2,
    "max_gap_us": 150_000,
    "prediction_horizon_steps": 2,
    "minimum_iou": 0.05,
    "maximum_center_distance": 0.75,
    "maximum_cost": 0.85,
    "iou_weight": 0.50,
    "center_weight": 0.35,
    "scale_weight": 0.15,
}


def sha256_file(path: Path) -> str:
    """Hash an artifact without retaining it in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value: object) -> None:
    """Write deterministic scientific JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_prediction_seal(
    predictions_path: Path, seal_path: Path, contract: Mapping[str, Any]
) -> None:
    """Bind prediction bytes and every frozen producer dependency."""
    save_json(
        seal_path,
        {
            "artifact_type": "phase_ttc_track_followup_seal_v1",
            "predictions_sha256": sha256_file(predictions_path),
            "contract": dict(contract),
            "labels_opened": False,
        },
    )


def verify_seal_then_load_references(
    predictions_path: Path,
    seal_path: Path,
    expected_contract: Mapping[str, Any],
    reference_loader: Callable[[], ReferenceT],
) -> tuple[dict[str, Any], ReferenceT]:
    """Verify bytes and full contract before the first reference-loader call."""
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("predictions_sha256") != sha256_file(predictions_path):
        raise ValueError("prediction seal mismatch")
    if seal.get("contract") != dict(expected_contract):
        raise ValueError("contract seal mismatch")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    return predictions, reference_loader()


def _box_multiset(frames: Mapping[str, Any]) -> dict[tuple[str, str], list[tuple[float, ...]]]:
    return {
        (sequence_id, timestamp): sorted(
            tuple(map(float, item["box"])) for item in predictions
        )
        for sequence_id, by_time in frames.items()
        for timestamp, predictions in by_time.items()
    }


def assert_same_box_multisets(left: Mapping[str, Any], right: Mapping[str, Any]) -> None:
    """Fail unless two tracker outputs contain the exact same measured boxes per instant."""
    if _box_multiset(left) != _box_multiset(right):
        raise ValueError("tracker box multiset differs")


def observations_from_projected(
    projected: Sequence[tuple[Mapping[str, Any], tuple[float, float, float, float]]],
) -> list[DetectionObservation]:
    """Convert frozen projected cuboids to measured tracker observations."""
    return [
        DetectionObservation(
            detection_id=str(index),
            class_name=str(prediction["class_name"]),
            score=float(prediction["score"]),
            event_square=box,
        )
        for index, (prediction, box) in enumerate(projected)
    ]


def _matched_predictions(
    frames: Mapping[str, Any], truth: Mapping[str, Any], threshold: float
) -> dict[tuple[str, str, str], tuple[Mapping[str, Any], float]]:
    matched: dict[tuple[str, str, str], tuple[Mapping[str, Any], float]] = {}
    for sequence_id, by_time in frames.items():
        for timestamp, predictions in by_time.items():
            references = truth[sequence_id][timestamp]
            overlap = np.asarray(
                [
                    [
                        box_iou(tuple(prediction["box"]), tuple(reference["box"]))
                        for reference in references
                    ]
                    for prediction in predictions
                ],
                dtype=np.float64,
            ).reshape(len(predictions), len(references))
            eligible = overlap >= threshold
            utility = eligible * (min(overlap.shape) + 1 + overlap)
            pairs = zip(*linear_sum_assignment(utility, maximize=True), strict=True)
            for prediction_index, reference_index in pairs:
                if eligible[prediction_index, reference_index]:
                    reference = references[reference_index]
                    key = (sequence_id, timestamp, str(reference["id"]))
                    matched[key] = (predictions[prediction_index], float(reference["ttc"]))
    return matched


def _mae(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def paired_ttc_support(
    followup: Mapping[str, Any],
    original: Mapping[str, Any],
    truth: Mapping[str, Any],
    threshold: float,
    arm: str,
) -> dict[str, Any]:
    """Partition valid TTC estimates into common, newly covered and lost reference objects."""
    follow_matches = _matched_predictions(followup, truth, threshold)
    original_matches = _matched_predictions(original, truth, threshold)

    def valid(
        matches: Mapping[tuple[str, str, str], tuple[Mapping[str, Any], float]],
    ) -> set[tuple[str, str, str]]:
        return {
            key
            for key, (prediction, reference_ttc) in matches.items()
            if prediction.get("ttc", {}).get(arm) is not None and math.isfinite(reference_ttc)
        }

    follow_valid, original_valid = valid(follow_matches), valid(original_matches)
    common = follow_valid & original_valid
    newly_covered = follow_valid - original_valid
    lost = original_valid - follow_valid

    def errors(
        matches: Mapping[tuple[str, str, str], tuple[Mapping[str, Any], float]],
        keys: set[tuple[str, str, str]],
    ) -> list[float]:
        return [
            abs(float(matches[key][0]["ttc"][arm]) - matches[key][1]) for key in sorted(keys)
        ]

    return {
        "common": len(common),
        "newly_covered": len(newly_covered),
        "lost": len(lost),
        "followup_common_mae_seconds": _mae(errors(follow_matches, common)),
        "original_common_mae_seconds": _mae(errors(original_matches, common)),
        "newly_covered_mae_seconds": _mae(errors(follow_matches, newly_covered)),
        "lost_original_mae_seconds": _mae(errors(original_matches, lost)),
    }


def prediction_contract(heads: Mapping[str, Any]) -> dict[str, Any]:
    """Bind every label-free input and executable dependency."""
    inference = json.loads(INFERENCE.read_text(encoding="utf-8"))
    return {
        "protocol_sha256": sha256_file(PROTOCOL),
        "design_sha256": sha256_file(DESIGN),
        "tracker_sha256": sha256_file(Path(__file__).with_name("tracker.py")),
        "runner_sha256": sha256_file(Path(__file__)),
        "schedule_sha256": sha256_file(ARCHIVED_PILOT),
        "tokens_sha256": sha256_file(TOKENS),
        "inference_sha256": sha256_file(INFERENCE),
        "inference_source_sha256": inference["inference_source_sha256"],
        "original_predictions_sha256": sha256_file(ORIGINAL_PREDICTIONS),
        "original_seal_sha256": sha256_file(ORIGINAL_SEAL),
        "tracker_config": TRACKER_CONFIG,
        "head_checkpoints": {name: heads[name].sha256 for name in ARMS},
    }


def predict(raw: Path, eap: Path, output: Path) -> None:
    """Replay frozen boxes through the persistent tracker and seal before labels."""
    import torch

    from e_jepa_ttc.data.eap import EAPEventReader
    from operational import per_object_events as pilot
    from operational.detector.run_learned_control import select_projected
    from operational.saturation_scale import content_scale as cs
    from operational.variant_latency.run import HeadRunner

    torch.set_num_threads(1)  # type: ignore[attr-defined]
    archived = json.loads(ARCHIVED_PILOT.read_text(encoding="utf-8"))
    schedule = archived["schedule"]
    tokens = json.loads(TOKENS.read_text(encoding="utf-8"))
    inference = json.loads(INFERENCE.read_text(encoding="utf-8"))
    original = json.loads(ORIGINAL_PREDICTIONS.read_text(encoding="utf-8"))
    original_seal = json.loads(ORIGINAL_SEAL.read_text(encoding="utf-8"))
    if original_seal.get("predictions_sha256") != sha256_file(ORIGINAL_PREDICTIONS):
        raise ValueError("original tracker prediction seal mismatch")
    if tokens["calendar"] != schedule or inference["sample_tokens"] != tokens["sample_tokens"]:
        raise ValueError("frozen token/calendar population mismatch")
    if tokens.get("reserved_overlap") != []:
        raise ValueError("reserved sequence reached follow-up")
    media = pd.read_parquet(
        eap / "data/train.parquet",
        columns=["sample_token", "sequence_id", "K_event", "T_event_ego"],
    ).set_index("sample_token")
    token_iterator = iter(tokens["sample_tokens"])
    heads = {name: HeadRunner(name, ROOT, "cpu") for name in ARMS}
    frames: dict[str, Any] = {}
    timing: dict[str, Any] = {}
    for sequence_id in sorted(schedule):
        tracker = PersistentCausalTracker(**TRACKER_CONFIG)
        histories: dict[str, dict[int, pilot.Box]] = {}
        integrals: dict[int, np.ndarray] = {}
        reader = EAPEventReader(raw / "data/train" / sequence_id / "events.h5")
        frames[sequence_id] = {}
        began = time.perf_counter()
        reader.open()
        try:
            for step, (now, event_end) in enumerate(schedule[sequence_id]):
                token = next(token_iterator)
                if not token.startswith(sequence_id + ":"):
                    raise ValueError("token order differs from calendar")
                row = media.loc[token]
                projected = select_projected(
                    inference["predictions"][token], row.K_event, row.T_event_ego
                )
                assignments = tracker.update(
                    int(now), observations_from_projected(projected)
                ).assignments
                end = int(event_end) // 1000 * 1000
                packet = reader.read_window(end - cs.TAU_US, end)
                integral = cs.integral_image(packet["x"], packet["y"])
                integrals[int(now)] = integral
                integrals.pop(int(now) - 7 * pilot.STEP, None)
                current = []
                for assignment in assignments:
                    track_id = assignment.track.object_id
                    box = [float(value) for value in assignment.detection.event_square]
                    history = histories.setdefault(track_id, {})
                    history[int(now)] = box
                    if step >= pilot.WARMUP:
                        ttc = (
                            pilot.predict_heads(heads, history, int(now), integrals)
                            if assignment.phase_admissible
                            else {}
                        )
                        current.append({"id": track_id, "box": box, "ttc": ttc})
                if step >= pilot.WARMUP:
                    frames[sequence_id][str(now)] = current
        finally:
            reader.close()
        timing[sequence_id] = {"elapsed_seconds": time.perf_counter() - began}
        print(f"{sequence_id}: complete", flush=True)
    try:
        next(token_iterator)
    except StopIteration:
        pass
    else:
        raise ValueError("unused inference token")
    assert_same_box_multisets(frames, original["frames"])
    payload = {"schedule": schedule, "frames": frames, "timing_by_sequence": timing}
    output.mkdir(parents=True, exist_ok=True)
    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    if predictions_path.exists() or seal_path.exists():
        raise FileExistsError("follow-up evidence already exists")
    save_json(predictions_path, payload)
    write_prediction_seal(predictions_path, seal_path, prediction_contract(heads))
    print(f"sealed {sha256_file(predictions_path)}", flush=True)


def _success_gates(
    scores: Mapping[str, Any], support: Mapping[str, Any], bootstrap: Mapping[str, Any]
) -> dict[str, Any]:
    localization_equal = all(
        scores[threshold]["followup"][field] == scores[threshold]["original"][field]
        for threshold in ("0.5", "0.3")
        for field in ("objects", "proposals", "matched")
    )
    coverage = all(
        scores["0.5"]["followup"]["arms"][arm]["with_ttc"] >= 37 for arm in ARMS
    )
    bootstrap_nonnegative = all(
        bootstrap["0.5"][arm]["ci95_percentage_points"][0] >= 0 for arm in ARMS
    )
    common_noninferior = all(
        support["0.5"][arm]["followup_common_mae_seconds"]
        <= support["0.5"][arm]["original_common_mae_seconds"] + 0.5
        for arm in ARMS
    )
    return {
        "localization_identical": localization_equal,
        "iou_0_5_ttc_at_least_37": coverage,
        "bootstrap_lower_bound_nonnegative": bootstrap_nonnegative,
        "common_support_mae_noninferior_0_5_seconds": common_noninferior,
        "primary_success": (
            localization_equal and coverage and bootstrap_nonnegative and common_noninferior
        ),
    }


def score(output: Path, garl: Path, report_directory: Path) -> None:
    """Verify the label-free seal, then score paired tracker outputs once."""
    from operational import per_object_events as pilot
    from operational.variant_latency.run import HeadRunner

    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    archived_seal = json.loads(ARCHIVED_PILOT_SEAL.read_text(encoding="utf-8"))
    if archived_seal["sha256"] != sha256_file(ARCHIVED_PILOT):
        raise ValueError("archived schedule seal mismatch")
    original_seal = json.loads(ORIGINAL_SEAL.read_text(encoding="utf-8"))
    if original_seal["predictions_sha256"] != sha256_file(ORIGINAL_PREDICTIONS):
        raise ValueError("original predictions seal mismatch")
    heads = {name: HeadRunner(name, ROOT, "cpu") for name in ARMS}

    def load_references() -> pilot.Frames:
        schedule = json.loads(predictions_path.read_text(encoding="utf-8"))["schedule"]
        return pilot.references(garl, schedule)

    followup, truth = verify_seal_then_load_references(
        predictions_path, seal_path, prediction_contract(heads), load_references
    )
    original = json.loads(ORIGINAL_PREDICTIONS.read_text(encoding="utf-8"))
    if followup["schedule"] != original["schedule"]:
        raise ValueError("tracker calendars differ")
    assert_same_box_multisets(followup["frames"], original["frames"])
    scores: dict[str, Any] = {}
    support: dict[str, Any] = {}
    bootstrap: dict[str, Any] = {}
    for threshold in (0.5, 0.3):
        key = str(threshold)
        scores[key] = {
            "followup": pilot.score(followup["frames"], truth, threshold),
            "original": pilot.score(original["frames"], truth, threshold),
        }
        support[key] = {
            arm: paired_ttc_support(
                followup["frames"], original["frames"], truth, threshold, arm
            )
            for arm in ARMS
        }
        bootstrap[key] = {
            arm: paired_sequence_bootstrap(
                _sequence_counts(followup["frames"], truth, threshold, arm),
                _sequence_counts(original["frames"], truth, threshold, arm),
                seed=20261129,
                replicates=10_000,
            )
            for arm in ARMS
        }
    gates = _success_gates(scores, support, bootstrap)
    results = {
        "artifact_type": "phase_ttc_track_followup_results_v1",
        "status": "complete_development_exposed",
        "prediction_sha256": sha256_file(predictions_path),
        "protocol_sha256": sha256_file(PROTOCOL),
        "scores": scores,
        "support": support,
        "paired_ttc_bootstrap": bootstrap,
        "success_gates": gates,
        "timing_by_sequence": followup["timing_by_sequence"],
        "claim_boundary": "same historically exposed dev12; not CV or streaming evidence",
        "reserved_block_opened": False,
    }
    save_json(report_directory / "RESULTS.json", results)
    lines = [
        "# WP7 · Follow-up de tracking causal persistente",
        "",
        "Mismas propuestas congeladas y misma población expuesta; no es CV ni streaming.",
        "",
        "| IoU | Tracker | Localizadas | TTC GEO | TTC CS | Switches/pares |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for threshold in ("0.5", "0.3"):
        for tracker_name in ("followup", "original"):
            row = scores[threshold][tracker_name]
            lines.append(
                f"| {threshold} | {tracker_name} | {row['matched']}/{row['objects']} | "
                f"{row['arms']['GEO_LEARNED']['with_ttc']} | "
                f"{row['arms']['GEO_ROBUST_AUG_CS']['with_ttc']} | "
                f"{row['id_switches']}/{row['adjacent_pairs']} |"
            )
    lines += ["", "## Soporte pareado", ""]
    for threshold in ("0.5", "0.3"):
        for arm in ARMS:
            item = support[threshold][arm]
            lines.append(
                f"- IoU {threshold}, {arm}: común {item['common']}, nuevo "
                f"{item['newly_covered']}, perdido {item['lost']}; MAE común follow-up/original "
                f"{item['followup_common_mae_seconds']}/{item['original_common_mae_seconds']} s; "
                f"MAE nuevo {item['newly_covered_mae_seconds']} s."
            )
    lines += ["", "## Gates preregistrados", ""]
    lines.extend(f"- {name}: `{value}`." for name, value in gates.items())
    lines += [
        "",
        "Predicciones, método, constantes, código, calendario, cajas y checkpoints se sellaron "
        "antes de cargar referencias. Las ocho secuencias reservadas no se abrieron.",
        "",
    ]
    (report_directory / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the label-free prediction phase or later sealed scoring phase."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--eap", type=Path, required=True)
    parser.add_argument("--garl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=PROTOCOL.parent)
    args = parser.parse_args(argv)
    if args.action == "predict":
        predict(args.raw, args.eap, args.out)
    else:
        score(args.out, args.garl, args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
