"""Produce, seal, and score the fixed detector-memory arms on dev20."""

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
import torch
from scipy.optimize import linear_sum_assignment

from e_jepa_ttc.detection.causal_tracker import DetectionObservation, box_iou
from operational import per_object_events as pilot
from operational.detector.track_followup.run import TRACKER_CONFIG, _matched_predictions
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_detector226 import evaluate as base
from operational.event_detector226.fast_tracker import ScalarCostTracker
from operational.event_detector226.train import CenterDetector, decode
from operational.event_detector_memory.selection import proposal_arms

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/sota_20261121/event_detector_memory/PROTOCOL.md"
TOKENS_226 = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json"
TOKENS_264 = (
    ROOT / "artifacts/sota_20261121/detector/track_followup_dev20_temporal/tokens.json"
)
FROZEN_PROPOSALS = ROOT / "artifacts/sota_20261121/event_detector226/proposals.json"
CANDIDATE_PROPOSALS = ROOT / "artifacts/sota_20261121/event_detector_aug/proposals.json"
FROZEN_MODEL = ROOT / "artifacts/sota_20261121/event_detector226/model.pt"
CANDIDATE_MODEL = ROOT / "artifacts/sota_20261121/event_detector_aug/model.pt"
ARMS = ("dual_16_16", "carry_previous", "event_corrected_previous")
EXPECTED_OBJECTS = {"226": 226, "264": 264}


def _models(device: torch.device) -> tuple[CenterDetector, CenterDetector]:
    loaded = []
    for path in (FROZEN_MODEL, CANDIDATE_MODEL):
        model = CenterDetector().to(device=device, memory_format=torch.channels_last)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        loaded.append(model.eval())
    return loaded[0], loaded[1]


def _observations(rows: Sequence[Sequence[float]]) -> list[DetectionObservation]:
    return [
        DetectionObservation(
            detection_id=str(index),
            class_name="object",
            score=float(row[4]),
            event_square=tuple(map(float, row[:4])),
        )
        for index, row in enumerate(rows)
    ]


def _input_hashes(panel: str, tokens_path: Path, cache: Path) -> dict[str, Any]:
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    cache_files = {
        f"{sequence_id}.npz": sha256_file(cache / f"{sequence_id}.npz")
        for sequence_id in tokens["sequence_ids"]
    }
    hashes: dict[str, Any] = {
        "protocol_sha256": sha256_file(PROTOCOL),
        "runner_sha256": sha256_file(Path(__file__)),
        "selection_sha256": sha256_file(Path(__file__).with_name("selection.py")),
        "tokens_sha256": sha256_file(tokens_path),
        "frozen_model_sha256": sha256_file(FROZEN_MODEL),
        "candidate_model_sha256": sha256_file(CANDIDATE_MODEL),
        "calibration_models_sha256": sha256_file(base.MODELS),
        "cache_npz_sha256": cache_files,
    }
    if panel == "226":
        hashes.update(
            frozen_proposals_sha256=sha256_file(FROZEN_PROPOSALS),
            candidate_proposals_sha256=sha256_file(CANDIDATE_PROPOSALS),
        )
    receipt = cache / "receipt.json"
    hashes["cache_receipt_sha256"] = sha256_file(receipt) if receipt.exists() else None
    return hashes


def predict(panel: str, cache: Path, output: Path, device: torch.device) -> None:
    """Run all label-free arms and seal them before reference access."""
    if output.exists():
        raise FileExistsError("choose a new detector-memory prediction directory")
    tokens_path = TOKENS_226 if panel == "226" else TOKENS_264
    tokens = json.loads(tokens_path.read_text(encoding="utf-8"))
    if tokens.get("reserved_overlap", []) != []:
        raise ValueError("reserved sequence reached detector-memory prediction")
    receipt_path = cache / "receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("tokens_sha256") not in (None, sha256_file(tokens_path)):
            raise ValueError("cache receipt token hash differs from panel calendar")
        if receipt.get("labels_opened") not in (None, False):
            raise ValueError("cache receipt indicates label access")
    frozen_cache = (
        json.loads(FROZEN_PROPOSALS.read_text(encoding="utf-8"))
        if panel == "226"
        else None
    )
    candidate_cache = (
        json.loads(CANDIDATE_PROPOSALS.read_text(encoding="utf-8"))
        if panel == "226"
        else None
    )
    models = _models(device) if panel == "264" else None
    calibration = json.loads(base.MODELS.read_text(encoding="utf-8"))["models"][base.HEAD]
    head = base.HeadRunner(base.HEAD, ROOT, "cpu")
    frames: dict[str, dict[str, Any]] = {arm: {} for arm in ARMS}
    proposal_counts = {arm: 0 for arm in ARMS}
    timing: dict[str, Any] = {}
    torch.set_num_threads(2)
    with torch.inference_mode():
        for sequence_id in tokens["sequence_ids"]:
            cache_path = cache / f"{sequence_id}.npz"
            with np.load(cache_path) as values:
                images_np = values["images"]
                times = values["times"].tolist()
            calendar_times = [int(row[0]) for row in tokens["calendar"][sequence_id]]
            if times != calendar_times:
                raise ValueError(f"cache calendar mismatch for {sequence_id}")
            network_seconds = 0.0
            if models is not None:
                batch = (torch.from_numpy(images_np).to(device).float() / 255.0).contiguous(
                    memory_format=torch.channels_last
                )
                began = time.perf_counter()
                frozen_by_tick = decode(models[0](batch))
                candidate_by_tick = decode(models[1](batch))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                network_seconds = time.perf_counter() - began
            else:
                assert frozen_cache is not None and candidate_cache is not None
                frozen_by_tick = [frozen_cache[sequence_id][str(now)] for now in times]
                candidate_by_tick = [candidate_cache[sequence_id][str(now)] for now in times]

            trackers = {arm: ScalarCostTracker(**TRACKER_CONFIG) for arm in ARMS}
            histories: dict[str, dict[str, Any]] = {arm: {} for arm in ARMS}
            for arm in ARMS:
                frames[arm][sequence_id] = {}
            previous_dual: list[list[float]] = []
            replay_began = time.perf_counter()
            for step, (now, raster, frozen, candidate) in enumerate(
                zip(times, images_np, frozen_by_tick, candidate_by_tick, strict=True)
            ):
                arms = proposal_arms(frozen, candidate, previous_dual, raster)
                for arm, rows in arms.items():
                    emitted = base._emit(
                        trackers[arm].update(int(now), _observations(rows)).assignments,
                        histories[arm],
                        int(now),
                        head,
                        calibration,
                    )
                    if step >= 8:
                        frames[arm][sequence_id][str(int(now))] = emitted
                        proposal_counts[arm] += len(rows)
                previous_dual = arms["dual_16_16"]
            timing[sequence_id] = {
                "network_seconds": network_seconds,
                "selection_tracker_head_seconds": time.perf_counter() - replay_began,
            }
            print(f"{panel}:{sequence_id}: complete", flush=True)

    output.mkdir(parents=True)
    predictions_path = output / "predictions.json"
    save_json(
        predictions_path,
        {
            "schema": "phase_ttc_event_detector_memory_predictions_v1",
            "panel": panel,
            "schedule": tokens["calendar"],
            "frames": frames,
            "proposal_counts_scored_ticks": proposal_counts,
                "runtime_diagnostic_by_sequence_not_latency_claim": timing,
            "configuration": {
                "arms": list(ARMS),
                "tracker": TRACKER_CONFIG,
                "head": base.HEAD,
                "calibration": "pilot12_isotonic",
                "memory": "one_tick_previous_dual_score_decay_0.95",
                "correction": "analytic_current_causal_raster_weighted_quantiles",
                "references_opened": False,
            },
        },
    )
    save_json(
        output / "seal.json",
        {
            "schema": "phase_ttc_event_detector_memory_seal_v1",
            "panel": panel,
            "predictions_sha256": sha256_file(predictions_path),
            **_input_hashes(panel, tokens_path, cache),
            "geo_head_sha256": head.sha256,
            "references_opened": False,
        },
    )


def _localization_support(
    candidate: Mapping[str, Any], baseline: Mapping[str, Any], truth: Mapping[str, Any]
) -> dict[str, int]:
    candidate_keys = set(_matched_predictions(candidate, truth, 0.5))
    baseline_keys = set(_matched_predictions(baseline, truth, 0.5))
    return {
        "common": len(candidate_keys & baseline_keys),
        "gained": len(candidate_keys - baseline_keys),
        "lost": len(baseline_keys - candidate_keys),
    }


def _persistent_false_tracks(
    frames: Mapping[str, Any], truth: Mapping[str, Any]
) -> dict[str, Any]:
    episodes = 0
    maximum_episode_ticks = 0
    episode_emissions = 0
    track_ids: set[tuple[str, str]] = set()
    never_matched_ids: set[tuple[str, str]] = set()
    unmatched_emissions = 0
    ticks = 0
    for sequence_id, by_time in frames.items():
        states: dict[str, list[tuple[int, bool]]] = defaultdict(list)
        ever_matched: dict[str, bool] = defaultdict(bool)
        for tick_index, (timestamp, predictions) in enumerate(by_time.items()):
            ticks += 1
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
            matched_indices: set[int] = set()
            if overlap.size:
                eligible = overlap >= 0.5
                utility = eligible * (min(overlap.shape) + 1 + overlap)
                for prediction_index, reference_index in zip(
                    *linear_sum_assignment(utility, maximize=True), strict=True
                ):
                    if eligible[prediction_index, reference_index]:
                        matched_indices.add(int(prediction_index))
            unmatched_emissions += len(predictions) - len(matched_indices)
            for index, prediction in enumerate(predictions):
                track_id = str(prediction["id"])
                matched = index in matched_indices
                states[track_id].append((tick_index, matched))
                ever_matched[track_id] = ever_matched[track_id] or matched
        for track_id, rows in states.items():
            run = 0
            has_episode = False
            prior_tick = -2
            for tick_index, matched in rows:
                run = run + 1 if not matched and tick_index == prior_tick + 1 else int(not matched)
                if run == 2:
                    episodes += 1
                    has_episode = True
                    episode_emissions += 2
                elif run > 2:
                    episode_emissions += 1
                maximum_episode_ticks = max(maximum_episode_ticks, run)
                prior_tick = tick_index
            key = (sequence_id, track_id)
            if has_episode:
                track_ids.add(key)
                if not ever_matched[track_id]:
                    never_matched_ids.add(key)
    return {
        "definition": (
            "at_least_two_consecutive_scored_ticks_without_iou_0.5_match_to_"
            "annotated_ttc_reference; not proof that an emitted object is nonexistent"
        ),
        "episodes": episodes,
        "maximum_episode_ticks": maximum_episode_ticks,
        "episode_emissions": episode_emissions,
        "track_ids": len(track_ids),
        "never_matched_track_ids": len(never_matched_ids),
        "unmatched_emissions": unmatched_emissions,
        "scored_ticks": ticks,
        "unmatched_emissions_per_tick": unmatched_emissions / ticks if ticks else None,
    }


def score(panel: str, cache: Path, output: Path, garl_root: Path, report: Path) -> None:
    """Verify the blind seal and only then load and score references."""
    tokens_path = TOKENS_226 if panel == "226" else TOKENS_264
    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    head = base.HeadRunner(base.HEAD, ROOT, "cpu")
    expected = {
        "predictions_sha256": sha256_file(predictions_path),
        **_input_hashes(panel, tokens_path, cache),
        "geo_head_sha256": head.sha256,
    }
    mismatches = {
        key: {"sealed": seal.get(key), "current": value}
        for key, value in expected.items()
        if seal.get(key) != value
    }
    if mismatches:
        raise ValueError(f"detector-memory seal mismatch: {mismatches}")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    if predictions["panel"] != panel:
        raise ValueError("prediction panel mismatch")
    schedule = {key: rows[8:] for key, rows in predictions["schedule"].items()}
    if sum(map(len, schedule.values())) != 160:
        raise ValueError("expected exactly 160 scored ticks")
    truth = pilot.references(garl_root, schedule)
    objects = sum(len(rows) for times in truth.values() for rows in times.values())
    if objects != EXPECTED_OBJECTS[panel]:
        raise ValueError(f"expected {EXPECTED_OBJECTS[panel]} objects, got {objects}")

    arms: dict[str, Any] = {}
    for arm, frames in predictions["frames"].items():
        matches = _matched_predictions(frames, truth, 0.5)
        arms[arm] = {
            "objects": objects,
            "localized": len(matches),
            "valid_ttc": sum(
                prediction.get("ttc", {}).get(base.HEAD) is not None
                and math.isfinite(float(prediction["ttc"][base.HEAD]))
                and math.isfinite(float(target))
                for prediction, target in matches.values()
            ),
            "proposals": predictions["proposal_counts_scored_ticks"][arm],
            "errors": base._bootstrap(base._error_rows(frames, truth)),
            "persistent_false_tracks": _persistent_false_tracks(frames, truth),
        }
    comparisons = {
        arm: {
            "localization": _localization_support(
                predictions["frames"][arm], predictions["frames"]["dual_16_16"], truth
            ),
            "valid_ttc": base._paired_support(
                predictions["frames"][arm], predictions["frames"]["dual_16_16"], truth
            ),
        }
        for arm in ARMS[1:]
    }
    results = {
        "schema": "phase_ttc_event_detector_memory_results_v1",
        "status": "complete_exposed_development_no_selection",
        "panel": panel,
        "objects": objects,
        "arms": arms,
        "comparisons_vs_dual_16_16": comparisons,
        "lineage": {
            "predictions_sha256": sha256_file(predictions_path),
            "seal_sha256": sha256_file(seal_path),
            "verified_inputs": expected,
        },
        "claim_boundary": "dev20 development only; no Test12, reserved data, or cloud",
    }
    report.mkdir(parents=True, exist_ok=True)
    save_json(report / f"RESULTS_{panel}.json", results)
    lines = [
        f"# Memoria causal del detector · panel {panel}",
        "",
        "Predicciones selladas antes de abrir referencias; desarrollo expuesto, sin selección.",
        "",
        "| Brazo | Propuestas | Localizados | TTC válido | MAE (IC95 secuencia) | "
        "Pistas falsas persistentes | Falsas/tick |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, item in arms.items():
        mae = item["errors"]["calibrated_mae"]
        false = item["persistent_false_tracks"]
        lines.append(
            f"| {arm} | {item['proposals']} | {item['localized']}/{objects} | "
            f"{item['valid_ttc']} | {mae['point_seconds']:.3f} "
            f"{mae['ci95_seconds']} | {false['never_matched_track_ids']} | "
            f"{false['unmatched_emissions_per_tick']:.3f} |"
        )
    lines += ["", "## Comparación con dual 16+16", ""]
    for arm, item in comparisons.items():
        loc, valid = item["localization"], item["valid_ttc"]
        paired = valid["paired_mae"]
        lines.append(
            f"- `{arm}` localización: común {loc['common']}, gana {loc['gained']}, "
            f"pierde {loc['lost']}. TTC válido: común {valid['common']}, gana "
            f"{valid['gained']}, pierde {valid['lost']}; MAE común candidato/dual "
            f"{paired.get('candidate_mae_seconds')}/{paired.get('baseline_mae_seconds')} s, "
            f"Δ {paired.get('delta_mae_seconds')} s, IC95 "
            f"{paired.get('delta_mae_ci95_seconds')}."
        )
    lines += [
        "",
        "Pista sin correspondencia persistente: ID con al menos dos ticks puntuables "
        "consecutivos sin match IoU 0,5 con una anotación TTC; la tabla cuenta los IDs "
        "que además nunca logran match. No implica que toda emisión no anotada sea un "
        "objeto inexistente, porque el GT puede ser incompleto.",
        "",
    ]
    (report / f"REPORT_{panel}.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--panel", choices=("226", "264"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument(
        "--report", type=Path, default=PROTOCOL.parent
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.action == "predict":
        predict(args.panel, args.cache, args.out, torch.device(args.device))
    else:
        score(args.panel, args.cache, args.out, args.garl, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
