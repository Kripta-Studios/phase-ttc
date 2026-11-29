"""Seal and score event-only and fixed hybrid proposals on the frozen 226-object panel."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from e_jepa_ttc.detection.causal_tracker import (
    DetectionObservation,
    TrackAssignment,
    box_iou,
)
from operational.detector.run_learned_control import select_projected
from operational.detector.track_followup.run import TRACKER_CONFIG, _matched_predictions
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_detector226.batch_geometry import batch_geometry
from operational.event_detector226.fast_tracker import ScalarCostTracker
from operational.phase_geometry import geometry
from operational.variant_latency.run import HeadRunner

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/sota_20261121/event_detector226/PROTOCOL.md"
PROPOSALS = ROOT / "artifacts/sota_20261121/event_detector226/proposals.json"
TRAINING = ROOT / "artifacts/sota_20261121/event_detector226/training.json"
MODEL = ROOT / "artifacts/sota_20261121/event_detector226/model.pt"
TOKENS = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json"
INFERENCE_DIRECTORY = (
    ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/inference_sequences"
)
MODELS = ROOT / "docs/sota_20261121/detector_calibration/run/MODELS.json"
HEAD = "GEO_LEARNED"
SEED = 20261129
REPLICATES = 10_000


def _event_rows(values: Sequence[Sequence[float]], limit: int = 32) -> list[list[float]]:
    rows = []
    for item in values[:limit]:
        if len(item) != 5 or not all(math.isfinite(float(value)) for value in item):
            raise ValueError("event proposal must contain five finite values")
        box = list(map(float, item[:4]))
        score = float(item[4])
        if box[2] <= box[0] or box[3] <= box[1] or not 0 <= score <= 1:
            raise ValueError("event proposal has invalid geometry or score")
        rows.append([*box, score])
    return rows


def _hybrid_rows(
    mono: Sequence[tuple[Mapping[str, Any], tuple[float, float, float, float]]],
    event: Sequence[Sequence[float]],
) -> list[list[float]]:
    selected = [
        [*map(float, box), float(prediction["score"])] for prediction, box in mono[:24]
    ]
    added = 0
    for candidate in _event_rows(event):
        if added == 8 or len(selected) == 32:
            break
        box = tuple(candidate[:4])
        if all(box_iou(box, tuple(existing[:4])) < 0.6 for existing in selected):
            selected.append(candidate)
            added += 1
    return selected


def _emit(
    assignments: Sequence[TrackAssignment],
    histories: dict[str, list[tuple[int, tuple[float, float, float, float]]]],
    now: int,
    head: HeadRunner,
    calibration: Mapping[str, Any],
) -> list[dict[str, Any]]:
    rows, indices, result = [], [], []
    for assignment in assignments:
        track_id = assignment.track.object_id
        box = tuple(map(float, assignment.detection.event_square))
        history = histories.setdefault(track_id, [])
        history.append((now, box))
        history[:] = [pair for pair in history if pair[0] >= now - geometry.WINDOW_US]
        result.append({"id": track_id, "box": list(box), "ttc": {}, "raw_ttc": None})
        if assignment.phase_admissible:
            rows.append(history)
            indices.append(len(result) - 1)
    if rows:
        values, anchors = batch_geometry(rows, now)
        with torch.inference_mode():
            raw = head.model(
                torch.from_numpy(values),
                torch.from_numpy(anchors),
                torch.zeros(len(rows), 2),
            )["ttc"].tolist()
        calibrated = np.interp(
            raw,
            calibration["x_thresholds"],
            calibration["y_thresholds"],
        )
        for index, raw_value, value in zip(indices, raw, calibrated, strict=True):
            result[index]["raw_ttc"] = float(raw_value)
            result[index]["ttc"][HEAD] = float(value)
    return result


def predict(eap_root: Path, output: Path) -> None:
    """Create and seal both proposal arms without loading reference annotations."""
    from operational.detector.track_followup_dev20 import run as dev20

    if output.exists():
        raise FileExistsError("choose a new event-detector output directory")
    tokens = json.loads(TOKENS.read_text(encoding="utf-8"))
    event = json.loads(PROPOSALS.read_text(encoding="utf-8"))
    mono_predictions, inference_hashes = dev20._load_inference_reports(tokens)
    if list(event) != tokens["sequence_ids"]:
        raise ValueError("event proposal sequence population differs")
    for sequence_id, clip in tokens["calendar"].items():
        if list(event[sequence_id]) != [str(int(item[0])) for item in clip]:
            raise ValueError(f"event proposal calendar differs for {sequence_id}")
    media = pd.read_parquet(
        eap_root / "data/train.parquet",
        columns=["sample_token", "sequence_id", "K_event", "T_event_ego"],
        filters=[("sequence_id", "in", tokens["sequence_ids"])],
    ).set_index("sample_token")
    models = json.loads(MODELS.read_text(encoding="utf-8"))
    calibration = models["models"][HEAD]
    head = HeadRunner(HEAD, ROOT, "cpu")
    token_iterator = iter(tokens["sample_tokens"])
    frames: dict[str, dict[str, Any]] = {
        "monodgp": {},
        "event_only": {},
        "hybrid": {},
    }
    proposal_counts = {name: 0 for name in frames}
    timing: dict[str, Any] = {}
    torch.set_num_threads(1)
    for sequence_id in tokens["sequence_ids"]:
        trackers = {
            "monodgp": ScalarCostTracker(**TRACKER_CONFIG),
            "event_only": ScalarCostTracker(**TRACKER_CONFIG),
            "hybrid": ScalarCostTracker(**TRACKER_CONFIG),
        }
        histories: dict[str, dict[str, Any]] = {
            "monodgp": {},
            "event_only": {},
            "hybrid": {},
        }
        for arm in frames:
            frames[arm][sequence_id] = {}
        began = time.perf_counter()
        for step, (now_value, _) in enumerate(tokens["calendar"][sequence_id]):
            now = int(now_value)
            token = next(token_iterator)
            row = media.loc[token]
            mono = select_projected(
                mono_predictions[token], row.K_event, row.T_event_ego
            )
            proposal_rows = {
                "monodgp": [
                    [*map(float, box), float(prediction["score"])]
                    for prediction, box in mono[:32]
                ],
                "event_only": _event_rows(event[sequence_id][str(now)]),
                "hybrid": _hybrid_rows(mono, event[sequence_id][str(now)]),
            }
            for arm, values in proposal_rows.items():
                if step >= 8:
                    proposal_counts[arm] += len(values)
                observations = [
                    DetectionObservation(
                        detection_id=str(index),
                        class_name="object",
                        score=float(value[4]),
                        event_square=tuple(value[:4]),
                    )
                    for index, value in enumerate(values)
                ]
                assignments = trackers[arm].update(now, observations).assignments
                emitted = _emit(assignments, histories[arm], now, head, calibration)
                if step >= 8:
                    frames[arm][sequence_id][str(now)] = emitted
        timing[sequence_id] = {"replay_seconds": time.perf_counter() - began}
    try:
        next(token_iterator)
    except StopIteration:
        pass
    else:
        raise ValueError("unused MonoDGP inference token")
    output.mkdir(parents=True)
    predictions_path = output / "predictions.json"
    payload = {
        "schema": "phase_ttc_event_detector226_prediction_arms_v1",
        "schedule": tokens["calendar"],
        "frames": frames,
        "proposal_counts_scored_ticks": proposal_counts,
        "timing_by_sequence": timing,
        "configuration": {
            "monodgp": "top32_monodgp_rank_order_comparator",
            "event_only": "top32_event_rank_order",
            "hybrid": "top24_monodgp_plus_up_to8_event_iou_lt_0.6",
            "class_name": "object",
            "tracker": TRACKER_CONFIG,
            "head": HEAD,
            "calibration": "pilot12_isotonic",
        },
    }
    save_json(predictions_path, payload)
    save_json(
        output / "seal.json",
        {
            "schema": "phase_ttc_event_detector226_prediction_seal_v1",
            "predictions_sha256": sha256_file(predictions_path),
            "protocol_sha256": sha256_file(PROTOCOL),
            "runner_sha256": sha256_file(Path(__file__)),
            "proposals_sha256": sha256_file(PROPOSALS),
            "training_sha256": sha256_file(TRAINING),
            "model_sha256": sha256_file(MODEL),
            "tokens_sha256": sha256_file(TOKENS),
            "monodgp_inference_sha256": dict(sorted(inference_hashes.items())),
            "calibration_models_sha256": sha256_file(MODELS),
            "geo_head_sha256": head.sha256,
            "references_opened": False,
        },
    )


def _error_rows(
    frames: Mapping[str, Any], truth: Mapping[str, Any]
) -> dict[str, list[tuple[float, float]]]:
    matches = _matched_predictions(frames, truth, 0.5)
    rows: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for key, (prediction, target) in matches.items():
        value = prediction.get("ttc", {}).get(HEAD)
        raw = prediction.get("raw_ttc")
        if value is not None and raw is not None and math.isfinite(float(target)):
            rows[key[0]].append((float(value) - float(target), float(raw) - float(target)))
    for sequence_id in truth:
        rows.setdefault(sequence_id, [])
    return dict(rows)


def _bootstrap(rows: Mapping[str, Sequence[tuple[float, float]]]) -> dict[str, Any]:
    sequences = sorted(rows)
    flat = np.asarray([item for sequence in sequences for item in rows[sequence]], dtype=float)
    if not len(flat):
        return {"denominator": 0}
    rng = np.random.default_rng(SEED)
    draws = np.full((REPLICATES, 4), np.nan)
    for index in range(REPLICATES):
        selected = rng.choice(sequences, len(sequences), replace=True)
        values = [item for sequence in selected for item in rows[str(sequence)]]
        if values:
            array = np.asarray(values)
            draws[index] = [
                np.mean(array[:, 0]),
                np.mean(np.abs(array[:, 0])),
                np.mean(array[:, 1]),
                np.mean(np.abs(array[:, 1])),
            ]
    finite = draws[np.isfinite(draws).all(axis=1)]
    point = [
        np.mean(flat[:, 0]),
        np.mean(np.abs(flat[:, 0])),
        np.mean(flat[:, 1]),
        np.mean(np.abs(flat[:, 1])),
    ]
    names = ("calibrated_signed", "calibrated_mae", "raw_signed", "raw_mae")
    return {
        "denominator": len(flat),
        **{
            name: {
                "point_seconds": float(point[position]),
                "ci95_seconds": [
                    float(value) for value in np.quantile(finite[:, position], [0.025, 0.975])
                ],
            }
            for position, name in enumerate(names)
        },
        "bootstrap": {
            "unit": "whole_sequence",
            "replicates": REPLICATES,
            "seed": SEED,
        },
    }


def _valid_matches(
    frames: Mapping[str, Any], truth: Mapping[str, Any]
) -> dict[tuple[str, str, str], tuple[Mapping[str, Any], float]]:
    return {
        key: value
        for key, value in _matched_predictions(frames, truth, 0.5).items()
        if value[0].get("ttc", {}).get(HEAD) is not None
        and math.isfinite(float(value[1]))
    }


def _paired_support(
    candidate: Mapping[str, Any], baseline: Mapping[str, Any], truth: Mapping[str, Any]
) -> dict[str, Any]:
    candidate_matches = _valid_matches(candidate, truth)
    baseline_matches = _valid_matches(baseline, truth)
    candidate_keys, baseline_keys = set(candidate_matches), set(baseline_matches)
    common = candidate_keys & baseline_keys
    by_sequence: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for key in sorted(common):
        candidate_prediction, target = candidate_matches[key]
        baseline_prediction, _ = baseline_matches[key]
        candidate_error = abs(float(candidate_prediction["ttc"][HEAD]) - target)
        baseline_error = abs(float(baseline_prediction["ttc"][HEAD]) - target)
        by_sequence[key[0]].append((candidate_error, baseline_error))
    for sequence_id in truth:
        by_sequence.setdefault(sequence_id, [])
    flat = [pair for pairs in by_sequence.values() for pair in pairs]
    paired: dict[str, Any] = {"denominator": len(flat)}
    if flat:
        values = np.asarray(flat)
        rng = np.random.default_rng(SEED)
        sequences = sorted(by_sequence)
        draws = []
        for _ in range(REPLICATES):
            chosen = rng.choice(sequences, len(sequences), replace=True)
            sample = [pair for sequence in chosen for pair in by_sequence[str(sequence)]]
            if sample:
                array = np.asarray(sample)
                draws.append(float(np.mean(array[:, 0] - array[:, 1])))
        paired = {
            "denominator": len(flat),
            "candidate_mae_seconds": float(np.mean(values[:, 0])),
            "baseline_mae_seconds": float(np.mean(values[:, 1])),
            "delta_mae_seconds": float(np.mean(values[:, 0] - values[:, 1])),
            "delta_mae_ci95_seconds": [
                float(value) for value in np.quantile(draws, [0.025, 0.975])
            ],
            "bootstrap": {
                "unit": "whole_sequence",
                "replicates": REPLICATES,
                "seed": SEED,
            },
        }
    return {
        "common": len(common),
        "gained": len(candidate_keys - baseline_keys),
        "lost": len(baseline_keys - candidate_keys),
        "paired_mae": paired,
    }


def _score_legacy_warmup_denominator(
    output: Path, garl_root: Path, report_directory: Path
) -> None:
    """Retain the original scorer bytes for audit; do not call this implementation."""
    from operational import per_object_events as pilot

    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("predictions_sha256") != sha256_file(predictions_path):
        raise ValueError("event-detector prediction seal mismatch")
    if seal.get("runner_sha256") != sha256_file(Path(__file__)):
        raise ValueError("event-detector scorer bytes differ from prediction seal")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    truth = pilot.references(garl_root, predictions["schedule"])
    arms = {}
    for name, frames in predictions["frames"].items():
        matched = _matched_predictions(frames, truth, 0.5)
        valid = sum(
            prediction.get("ttc", {}).get(HEAD) is not None
            for prediction, _ in matched.values()
        )
        arms[name] = {
            "objects": sum(
                len(values) for by_time in truth.values() for values in by_time.values()
            ),
            "instants": sum(len(values) for values in frames.values()),
            "proposals": predictions["proposal_counts_scored_ticks"][name],
            "matched": len(matched),
            "valid_ttc": valid,
            "errors": _bootstrap(_error_rows(frames, truth)),
        }
    support = {
        name: _paired_support(frames, predictions["frames"]["monodgp"], truth)
        for name, frames in predictions["frames"].items()
        if name != "monodgp"
    }
    results = {
        "schema": "phase_ttc_event_detector226_results_v1",
        "status": "complete_development_exposed",
        "arms": arms,
        "support_vs_monodgp": support,
        "lineage": {
            "predictions_sha256": sha256_file(predictions_path),
            "seal_sha256": sha256_file(seal_path),
            "proposals_sha256": sha256_file(PROPOSALS),
        },
        "latency_boundary": (
            "proposal artifact contains no per-frame raster/network timings; latency must be "
            "reported from the separately instrumented local runner"
        ),
        "claim_boundary": (
            "dev20 development panel; event detector train identities disjoint, not external"
        ),
    }
    save_json(report_directory / "RESULTS.json", results)
    lines = [
        "# Detector nativo de eventos · panel 226",
        "",
        "Evaluación a IoU 0,5 con tracker persistente, `GEO_LEARNED` y calibración isotónica "
        "piloto12.",
        "",
        "| Brazo | Propuestas | Localizados | TTC válido | Error firmado (IC95) | MAE (IC95) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in ("monodgp", "event_only", "hybrid"):
        item = arms[name]
        errors = item["errors"]
        signed = errors["calibrated_signed"]
        mae = errors["calibrated_mae"]
        lines.append(
            f"| {name} | {item['proposals']} | {item['matched']}/{item['objects']} | "
            f"{item['valid_ttc']} | {signed['point_seconds']:.3f} "
            f"[{signed['ci95_seconds'][0]:.3f}, {signed['ci95_seconds'][1]:.3f}] | "
            f"{mae['point_seconds']:.3f} [{mae['ci95_seconds'][0]:.3f}, "
            f"{mae['ci95_seconds'][1]:.3f}] |"
        )
    lines += ["", "## Soporte frente a MonoDGP", ""]
    for name in ("event_only", "hybrid"):
        item = support[name]
        paired = item["paired_mae"]
        lines.append(
            f"- {name}: común {item['common']}, ganado {item['gained']}, perdido "
            f"{item['lost']}; MAE pareado candidato/MonoDGP "
            f"{paired.get('candidate_mae_seconds')}/{paired.get('baseline_mae_seconds')} s, "
            f"Δ {paired.get('delta_mae_seconds')} "
            f"(IC95 {paired.get('delta_mae_ci95_seconds')})."
        )
    lines += [
        "",
        "Los IC remuestrean secuencias completas. El artefacto de propuestas no incluye tiempos "
        "por frame; rasterización y red se informan solo desde el runner local instrumentado.",
        "",
    ]
    report_directory.mkdir(parents=True, exist_ok=True)
    (report_directory / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def score(output: Path, garl_root: Path, report_directory: Path) -> None:
    """Delegate to the corrected exact-160-tick scorer."""
    from operational.event_detector226.score import score as corrected_score

    corrected_score(output, garl_root, report_directory)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--eap", type=Path, default=Path(r"E:\eAP_dataset"))
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, default=PROTOCOL.parent)
    args = parser.parse_args(argv)
    if args.action == "predict":
        predict(args.eap, args.out)
    else:
        score(args.out, args.garl, args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
