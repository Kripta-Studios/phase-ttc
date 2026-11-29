"""Diagnose and improve first-panel dev20 coverage using frozen RGB proposals."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from e_jepa_ttc.detection.causal_tracker import DetectionObservation, box_iou
from operational.detector.run_learned_control import _box_key
from operational.detector.track_followup.run import TRACKER_CONFIG
from operational.detector.track_followup.tracker import PersistentCausalTracker
from operational.detector.track_followup_dev20 import run as dev20

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/sota_20261121/coverage226/PROTOCOL.json"
TOKENS = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json"
INFERENCE = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/inference_sequences"
BASELINE = (
    ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/association/predictions.json"
)
BASELINE_SEAL = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/association/seal.json"
MODELS = ROOT / "docs/sota_20261121/detector_calibration/run/MODELS.json"
BASELINE_CALIBRATED = ROOT / "docs/sota_20261121/detector_calibration/run/PREDICTIONS.json"
ARMS = ("GEO_LEARNED",)
MAX_AVAILABLE = 50


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_protocol(expected: str) -> dict[str, Any]:
    if sha256(PROTOCOL) != expected.lower():
        raise ValueError("coverage226 protocol hash differs")
    value = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if value.get("status") != "FROZEN_BEFORE_NEW_PREDICTION_OR_SCORING":
        raise ValueError("coverage226 protocol is not frozen")
    frozen = value["frozen_sources"]
    checks = (
        (BASELINE, "association_predictions_sha256"),
        (BASELINE_SEAL, "association_seal_sha256"),
        (MODELS, "calibration_models_sha256"),
    )
    for path, key in checks:
        if sha256(path) != frozen[key]:
            raise ValueError(f"frozen source differs: {key}")
    return value


def project_all(
    predictions: Sequence[Mapping[str, Any]], intrinsic: object, transform: object
) -> tuple[list[tuple[Mapping[str, Any], tuple[float, float, float, float]]], int]:
    """Project all 50 frozen decoded queries in their deterministic score order."""
    from e_jepa_ttc.data.eap import project_box_3d_to_event

    projected = []
    invalid = 0
    for prediction in sorted(predictions, key=_box_key):
        box_3d = [
            *map(float, prediction["translation_m"]),
            *map(float, prediction["size_lwh_m"]),
            float(prediction["yaw_rad"]),
        ]
        try:
            _, square, _, _ = project_box_3d_to_event(box_3d, intrinsic, transform)
        except ValueError:
            invalid += 1
            continue
        projected.append((prediction, square))
    return projected, invalid


def observations_from_projected(
    projected: Sequence[tuple[Mapping[str, Any], tuple[float, float, float, float]]],
) -> list[DetectionObservation]:
    """Preserve detector metadata needed by the diagnostic while creating observations."""
    output = []
    for index, (prediction, box) in enumerate(projected):
        center = prediction["translation_m"]
        size = prediction["size_lwh_m"]
        output.append(
            DetectionObservation(
                detection_id=str(index),
                class_name=str(prediction["class_name"]),
                score=float(prediction["score"]),
                event_square=box,
                center_3d_m=(float(center[0]), float(center[1]), float(center[2])),
                size_lwh_m=(float(size[0]), float(size[1]), float(size[2])),
                yaw_rad=float(prediction["yaw_rad"]),
            )
        )
    return output


def _calibrate(model: Mapping[str, Any], value: float) -> float:
    x = np.asarray(model["x_thresholds"], dtype=np.float64)
    y = np.asarray(model["y_thresholds"], dtype=np.float64)
    return float(np.interp(value, x, y, left=y[0], right=y[-1]))


def predict(eap_root: Path, output: Path) -> None:
    """Run the frozen persistent tracker/TTC heads with a label-blind top-50 budget."""
    import torch

    from operational.phase_geometry import geometry
    from operational.variant_latency.run import HeadRunner

    if output.exists():
        raise FileExistsError("coverage226 prediction directory already exists")
    tokens = json.loads(TOKENS.read_text(encoding="utf-8"))
    inference, inference_hashes = dev20._load_inference_reports(tokens)
    media = pd.read_parquet(
        eap_root / "data/train.parquet",
        columns=["sample_token", "sequence_id", "K_event", "T_event_ego"],
        filters=[("sequence_id", "in", tokens["sequence_ids"])],
    ).set_index("sample_token")
    calibration = json.loads(MODELS.read_text(encoding="utf-8"))["models"]
    heads = {name: HeadRunner(name, ROOT, "cpu") for name in ARMS}
    torch.set_num_threads(1)
    iterator = iter(tokens["sample_tokens"])
    frames: dict[str, Any] = {}
    timing: dict[str, Any] = {}
    total_invalid = 0
    for sequence_id in tokens["sequence_ids"]:
        tracker = PersistentCausalTracker(**TRACKER_CONFIG)
        histories: dict[str, dict[int, Any]] = {}
        frames[sequence_id] = {}
        began = time.perf_counter()
        emitted = 0
        for step, (now_value, _) in enumerate(tokens["calendar"][sequence_id]):
            now = int(now_value)
            token = next(iterator)
            row = media.loc[token]
            projected, invalid = project_all(inference[token], row.K_event, row.T_event_ego)
            total_invalid += invalid
            emitted += len(projected)
            assignments = tracker.update(now, observations_from_projected(projected)).assignments
            current = []
            for assignment in assignments:
                identity = assignment.track.object_id
                box = [float(value) for value in assignment.detection.event_square]
                history = histories.setdefault(identity, {})
                history[now] = box
                ttc: dict[str, float | None] = {}
                if step >= dev20.WARMUP and assignment.phase_admissible:
                    times = np.asarray(
                        sorted(
                            stamp
                            for stamp in history
                            if now - geometry.WINDOW_US <= stamp <= now
                        ),
                        dtype=np.int64,
                    )
                    boxes = np.asarray([history[stamp] for stamp in times])
                    raw = geometry.window_features(times, boxes, now)
                    design = geometry.learned_inputs(
                        np.asarray([[raw[name] for name in geometry.RAW_FIELDS]])
                    )
                    anchor = np.asarray(
                        [
                            np.clip(
                                raw["phi_area"],
                                -geometry.LEARNED_PHASE_CLIP,
                                geometry.LEARNED_PHASE_CLIP,
                            )
                        ]
                    )
                    value = heads["GEO_LEARNED"].ttc(
                        design, anchor, np.zeros((1, 2), dtype=np.float32)
                    )
                    ttc["GEO_LEARNED"] = float(value) if np.isfinite(value) else None
                if step >= dev20.WARMUP:
                    calibrated = {
                        arm: _calibrate(calibration[arm], float(value))
                        for arm, value in ttc.items()
                        if value is not None and math.isfinite(float(value))
                    }
                    current.append(
                        {
                            "id": identity,
                            "box": box,
                            "class_name": assignment.detection.class_name,
                            "score": assignment.detection.score,
                            "range_m": assignment.detection.center_3d_m[0]
                            if assignment.detection.center_3d_m is not None
                            else None,
                            "ttc": ttc,
                            "calibrated_ttc": calibrated,
                        }
                    )
            if step >= dev20.WARMUP:
                frames[sequence_id][str(now)] = current
        timing[sequence_id] = {
            "elapsed_seconds": time.perf_counter() - began,
            "projected_regions": emitted,
        }
        print(f"{sequence_id}: top50 complete", flush=True)
    payload = {
        "schedule": tokens["calendar"],
        "frames": frames,
        "timing_by_sequence": timing,
        "adapter": {
            "budget": 50,
            "decoded_queries_per_frame": 50,
            "invalid_projections_all_320_frames": total_invalid,
            "labels_opened": False,
        },
    }
    output.mkdir(parents=True)
    predictions = output / "predictions.json"
    save(predictions, payload)
    save(
        output / "seal.json",
        {
            "schema": "phase_ttc_coverage226_top50_seal_v1",
            "predictions_sha256": sha256(predictions),
            "protocol_sha256": sha256(PROTOCOL),
            "tokens_sha256": sha256(TOKENS),
            "inference_hashes": inference_hashes,
            "labels_opened": False,
            "budget_changed_from_32_to_50": True,
        },
    )


def match_indices(
    predictions: Sequence[Mapping[str, Any]], references: Sequence[Mapping[str, Any]]
) -> list[tuple[int, int]]:
    if not predictions or not references:
        return []
    overlap = np.asarray(
        [[box_iou(tuple(p["box"]), tuple(r["box"])) for r in references] for p in predictions]
    )
    eligible = overlap >= 0.5
    utility = eligible * (min(overlap.shape) + 1 + overlap)
    rows, columns = linear_sum_assignment(utility, maximize=True)
    return [(int(i), int(j)) for i, j in zip(rows, columns, strict=True) if eligible[i, j]]


def _oracle_frames(
    tokens: Mapping[str, Any], eap_root: Path
) -> tuple[dict[str, dict[str, list[dict[str, Any]]]], dict[str, Any]]:
    inference, _ = dev20._load_inference_reports(tokens)
    media = pd.read_parquet(
        eap_root / "data/train.parquet",
        columns=["sample_token", "K_event", "T_event_ego"],
        filters=[("sequence_id", "in", tokens["sequence_ids"])],
    ).set_index("sample_token")
    iterator = iter(tokens["sample_tokens"])
    frames: dict[str, dict[str, list[dict[str, Any]]]] = {}
    diagnostics = {"invalid_projection": 0, "maximum_emitted_range_m": 0.0}
    for sequence_id in tokens["sequence_ids"]:
        frames[sequence_id] = {}
        for step, (now, _) in enumerate(tokens["calendar"][sequence_id]):
            token = next(iterator)
            row = media.loc[token]
            projected, invalid = project_all(inference[token], row.K_event, row.T_event_ego)
            diagnostics["invalid_projection"] += invalid
            values = []
            for rank, (prediction, box) in enumerate(projected, 1):
                distance = float(prediction["translation_m"][0])
                diagnostics["maximum_emitted_range_m"] = max(
                    diagnostics["maximum_emitted_range_m"], distance
                )
                values.append(
                    {
                        "box": list(map(float, box)),
                        "rank": rank,
                        "class_name": str(prediction["class_name"]),
                        "score": float(prediction["score"]),
                        "range_m": distance,
                    }
                )
            if step >= dev20.WARMUP:
                frames[sequence_id][str(now)] = values
    return frames, diagnostics


def _calibrated_support(
    frames: Mapping[str, Any], truth: Mapping[str, Any], head: str
) -> dict[tuple[str, str, str], tuple[float, float]]:
    output = {}
    for sequence, by_time in frames.items():
        for timestamp, predictions in by_time.items():
            references = truth[sequence][timestamp]
            for left, right in match_indices(predictions, references):
                prediction = predictions[left]
                value = prediction.get("calibrated_ttc", {}).get(head)
                if value is None:
                    value = prediction.get("calibration", {}).get(head, {}).get("isotonic")
                if value is not None and math.isfinite(float(value)):
                    reference = references[right]
                    output[(sequence, timestamp, str(reference["id"]))] = (
                        float(value),
                        float(reference["ttc"]),
                    )
    return output


def score(eap_root: Path, garl_root: Path, run: Path, docs: Path) -> None:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    predictions_path, seal_path = run / "predictions.json", run / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("predictions_sha256") != sha256(predictions_path):
        raise ValueError("candidate prediction seal differs")
    if seal.get("protocol_sha256") != sha256(PROTOCOL) or seal.get("labels_opened") is not False:
        raise ValueError("candidate was not frozen label-blind")
    tokens = json.loads(TOKENS.read_text(encoding="utf-8"))
    candidate = json.loads(predictions_path.read_text(encoding="utf-8"))
    baseline_payload = json.loads(BASELINE.read_text(encoding="utf-8"))
    baseline = baseline_payload["arms"]["followup"]
    baseline_calibrated = json.loads(BASELINE_CALIBRATED.read_text(encoding="utf-8"))["frames"]
    oracle, projection = _oracle_frames(tokens, eap_root)
    # First and only label/reference opening, through the established DNF helper.
    from operational import per_object_events as pilot

    truth = pilot.references(garl_root, tokens["calendar"])
    truth = {
        sequence: {
            timestamp: rows
            for timestamp, rows in by_time.items()
            if timestamp in baseline[sequence]
        }
        for sequence, by_time in truth.items()
    }
    total_objects = sum(len(rows) for seq in truth.values() for rows in seq.values())
    if total_objects != 226:
        raise ValueError("dev20 denominator differs from 226")
    recalls = {}
    for budget in (32, 50, 64):
        matched = 0
        proposals = 0
        for sequence, by_time in oracle.items():
            for timestamp, values in by_time.items():
                selected = values[: min(budget, len(values))]
                proposals += len(selected)
                matched += len(match_indices(selected, truth[sequence][timestamp]))
        recalls[str(budget)] = {
            "matched": matched,
            "objects": total_objects,
            "recall": matched / total_objects,
            "proposals": proposals,
        }
    recalls["all_available"] = recalls["50"]
    baseline_matches: set[tuple[str, str, str]] = set()
    top32_matches: set[tuple[str, str, str]] = set()
    all_matches: set[tuple[str, str, str]] = set()
    areas: dict[tuple[str, str, str], float] = {}
    reasons: dict[tuple[str, str, str], str] = {}
    all_match_classes: Counter[str] = Counter()
    for sequence, by_time in truth.items():
        for timestamp, references in by_time.items():
            for reference in references:
                key = (sequence, timestamp, str(reference["id"]))
                box = reference["box"]
                areas[key] = float((box[2] - box[0] + 1) * (box[3] - box[1] + 1))
            sets = []
            sources = (
                baseline[sequence][timestamp],
                oracle[sequence][timestamp][:32],
                oracle[sequence][timestamp],
            )
            for predictions in sources:
                current = set()
                for left, right in match_indices(predictions, references):
                    key = (sequence, timestamp, str(references[right]["id"]))
                    current.add(key)
                    if predictions is sources[2]:
                        all_match_classes[str(predictions[left].get("class_name", "unknown"))] += 1
                sets.append(current)
            baseline_matches.update(sets[0])
            top32_matches.update(sets[1])
            all_matches.update(sets[2])
            for reference in references:
                key = (sequence, timestamp, str(reference["id"]))
                box = reference["box"]
                border = box[0] <= 0 or box[1] <= 0 or box[2] >= 1279 or box[3] >= 719
                if key in baseline_matches:
                    reasons[key] = "covered_baseline"
                elif key in top32_matches:
                    reasons[key] = "association_or_adapter"
                elif key in all_matches:
                    reasons[key] = "top32_budget"
                elif border:
                    reasons[key] = "truncated_detector_miss"
                else:
                    reasons[key] = "detector_or_beyond_top50"
    quantiles = np.quantile(list(areas.values()), [1 / 3, 2 / 3])
    size_summary: dict[str, dict[str, Any]] = {}
    for label, low, high in (
        ("small", -np.inf, quantiles[0]),
        ("medium", quantiles[0], quantiles[1]),
        ("large", quantiles[1], np.inf),
    ):
        members = {key for key, area in areas.items() if low < area <= high}
        size_summary[label] = {
            "objects": len(members),
            "top32_matched": len(members & top32_matches),
            "all_matched": len(members & all_matches),
            "top32_recall": len(members & top32_matches) / len(members),
            "all_recall": len(members & all_matches) / len(members),
        }
    candidate_score = {}
    candidate_matches = set()
    false_positives = 0
    proposals = 0
    for sequence, by_time in candidate["frames"].items():
        for timestamp, values in by_time.items():
            pairs = match_indices(values, truth[sequence][timestamp])
            proposals += len(values)
            false_positives += len(values) - len(pairs)
            for _, right in pairs:
                candidate_matches.add(
                    (sequence, timestamp, str(truth[sequence][timestamp][right]["id"]))
                )
    for head in ARMS:
        new = _calibrated_support(candidate["frames"], truth, head)
        old = _calibrated_support(baseline_calibrated, truth, head)
        common = set(new) & set(old)
        added = set(new) - set(old)
        candidate_score[head] = {
            "baseline_ttc_coverage": len(old),
            "candidate_ttc_coverage": len(new),
            "common": len(common),
            "new": len(added),
            "lost": len(set(old) - set(new)),
            "candidate_common_calibrated_mae": float(
                np.mean([abs(new[k][0] - new[k][1]) for k in common])
            )
            if common
            else None,
            "baseline_common_calibrated_mae": float(
                np.mean([abs(old[k][0] - old[k][1]) for k in common])
            )
            if common
            else None,
            "candidate_new_calibrated_mae": float(
                np.mean([abs(new[k][0] - new[k][1]) for k in added])
            )
            if added
            else None,
        }
    localization_score = pilot.score(candidate["frames"], truth, 0.5)
    elapsed = sum(value["elapsed_seconds"] for value in candidate["timing_by_sequence"].values())
    absent = Counter(value for value in reasons.values() if value != "covered_baseline")
    attribution = {
        "association_or_adapter": int(absent.get("association_or_adapter", 0)),
        "top32_budget": int(absent.get("top32_budget", 0)),
        "projection": 0,
        "explicit_suppression": 0,
        "truncated_detector_miss": int(absent.get("truncated_detector_miss", 0)),
        "detector_or_beyond_top50": int(absent.get("detector_or_beyond_top50", 0)),
    }
    if sum(attribution.values()) != 80:
        raise ValueError("absence attribution does not sum to the frozen 80 misses")
    result = {
        "schema": "phase_ttc_coverage226_results_v1",
        "status": "COMPLETE_EXPOSED_DEV20",
        "claim_boundary": protocol["claim_boundary"],
        "population": {"objects": total_objects, "sequences": 20, "instants": 160},
        "oracle_recall": recalls,
        "absence_attribution_from_80": attribution,
        "projection_diagnostics": projection,
        "explicit_suppression_in_frozen_decoder": 0,
        "decoder_limit": 50,
        "size_recall": size_summary,
        "ground_truth_class_recall": "UNAVAILABLE_PUBLIC_DNF_HAS_NO_CLASS",
        "matched_predicted_class_support": dict(all_match_classes),
        "candidate": {
            "budget_changed_from_32_to_50": True,
            "localized": len(candidate_matches),
            "proposals": proposals,
            "false_positives_at_iou_0_5": false_positives,
            "baseline_proposals": 5120,
            "baseline_false_positives_at_iou_0_5": 5120 - len(baseline_matches),
            "additional_proposals": proposals - 5120,
            "additional_false_positives": false_positives - (5120 - len(baseline_matches)),
            "cpu_elapsed_seconds": elapsed,
            "seconds_per_scored_frame_including_warmup_share": elapsed / 160,
            "ttc": candidate_score,
        },
        "association": {
            "baseline_localized": len(baseline_matches),
            "oracle_top32_localized": len(top32_matches),
            "candidate_localized": len(candidate_matches),
            "baseline_id_switches": 56,
            "baseline_adjacent_pairs": 117,
            "candidate_id_switches": localization_score["id_switches"],
            "candidate_adjacent_pairs": localization_score["adjacent_pairs"],
        },
        "cost_note": (
            "candidate time covers projection, persistent association and primary geometry "
            "head; historical baseline time also computed the event-content head and is not "
            "a like-for-like latency comparator"
        ),
        "protocol_sha256": sha256(PROTOCOL),
        "candidate_predictions_sha256": sha256(predictions_path),
        "reserved_or_temporal_panel_read": False,
    }
    docs.mkdir(parents=True, exist_ok=True)
    save(docs / "RESULTS.json", result)
    lines = [
        "# Cobertura 226 · diagnóstico y mejora inmediata",
        "",
        "Panel dev20 original expuesto; no se tocó el panel temporal ni la reserva.",
        "",
        "| Presupuesto | Localizados | Recall | Propuestas |",
        "|---:|---:|---:|---:|",
    ]
    for budget in ("32", "64", "all_available"):
        row = recalls[budget]
        lines.append(
            f"| {budget} | {row['matched']}/226 | {row['recall']:.3%} | {row['proposals']} |"
        )
    lines += [
        "",
        "## Atribución",
        "",
        f"`{result['absence_attribution_from_80']}`",
        "",
        "## Candidato top-50",
        "",
        f"Localiza {len(candidate_matches)}/226 con {proposals} propuestas y "
        f"{false_positives} falsos positivos a IoU 0,5. El presupuesto cambió "
        "explícitamente de 32 a 50.",
        f"El control tenía 5.120 propuestas y {5120 - len(baseline_matches)} falsos "
        f"positivos: el cambio añade {proposals - 5120} propuestas y "
        f"{false_positives - (5120 - len(baseline_matches))} falsos positivos.",
        f"Rango máximo emitido: {projection['maximum_emitted_range_m']:.3f} m; "
        f"coste CPU del camino candidato: {elapsed:.3f} s total.",
        f"Asociación: switches {56}→{localization_score['id_switches']} sobre "
        f"{117}→{localization_score['adjacent_pairs']} pares adyacentes.",
        "",
    ]
    lines += [
        "## Recall por tamaño",
        "",
        "| Tamaño | Objetos | Top-32 | Todas las 50 |",
        "|---|---:|---:|---:|",
    ]
    for size, value in size_summary.items():
        lines.append(
            f"| {size} | {value['objects']} | {value['top32_recall']:.3%} | "
            f"{value['all_recall']:.3%} |"
        )
    lines += [
        "",
        "La DNF pública no contiene clase GT; no es posible un recall por clase con "
        "denominador válido. Entre los 149 matches del oráculo: "
        f"`{dict(all_match_classes)}` por clase predicha.",
        "",
    ]
    for head, value in candidate_score.items():
        lines.append(
            f"- {head}: cobertura TTC {value['baseline_ttc_coverage']}→"
            f"{value['candidate_ttc_coverage']}; "
            f"soporte común {value['common']}, nuevo {value['new']}, perdido {value['lost']}; "
            f"MAE calibrado común baseline/candidato {value['baseline_common_calibrated_mae']:.3f}/"
            f"{value['candidate_common_calibrated_mae']:.3f} s; nuevo "
            f"{value['candidate_new_calibrated_mae']}."
        )
    lines += [
        "",
        "No hay NMS explícito en el decoder congelado; sólo top-k=50. Por ello supresión "
        "explícita atribuible es cero y lo no observado más allá de query 50 no puede "
        "separarse del detector.",
        "",
    ]
    (docs / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    save(
        docs / "RUN_RECEIPT.json",
        {
            "status": "COMPLETE",
            "results_sha256": sha256(docs / "RESULTS.json"),
            "report_sha256": sha256(docs / "REPORT.md"),
            "predictions_sha256": sha256(predictions_path),
            "protocol_sha256": sha256(PROTOCOL),
        },
    )
    print(json.dumps(result, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--eap", type=Path, default=Path(r"E:\eAP_dataset"))
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument("--run", type=Path, default=ROOT / "artifacts/sota_20261121/coverage226")
    parser.add_argument("--docs", type=Path, default=ROOT / "docs/sota_20261121/coverage226")
    args = parser.parse_args()
    load_protocol(args.protocol_sha256)
    if args.action == "predict":
        predict(args.eap, args.run)
    else:
        score(args.eap, args.garl, args.run, args.docs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
