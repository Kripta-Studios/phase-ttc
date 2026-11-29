"""Independent second-clip replication of the fixed 16+16 event ensemble."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from e_jepa_ttc.detection.causal_tracker import DetectionObservation, box_iou
from operational import per_object_events as pilot
from operational.detector.track_followup.run import TRACKER_CONFIG, _matched_predictions
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_detector226 import evaluate as base
from operational.event_detector226.data import extract
from operational.event_detector226.fast_tracker import ScalarCostTracker
from operational.event_detector226.train import CenterDetector, decode
from operational.event_detector_aug.evaluate import _proposal_arms

ROOT = Path(__file__).resolve().parents[2]
TOKENS = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20_temporal/tokens.json"
PROTOCOL = ROOT / "docs/sota_20261121/event_detector_aug/PROTOCOL.md"
FROZEN_MODEL = ROOT / "artifacts/sota_20261121/event_detector226/model.pt"
CANDIDATE_MODEL = ROOT / "artifacts/sota_20261121/event_detector_aug/model.pt"


def prepare(eap_root: Path, cache: Path) -> None:
    """Materialize the already-fixed second-clip causal rasters without labels."""
    if cache.exists():
        raise FileExistsError("choose a new temporal raster cache")
    tokens = json.loads(TOKENS.read_text(encoding="utf-8"))
    started = time.perf_counter()
    for sequence_id in tokens["sequence_ids"]:
        clip = tokens["calendar"][sequence_id]
        times, ends = zip(*clip, strict=True)
        extract((eap_root, cache, sequence_id, times, ends, [[] for _ in times]))
    save_json(
        cache / "receipt.json",
        {
            "schema": "phase_ttc_event_detector_aug_temporal_cache_v1",
            "tokens_sha256": sha256_file(TOKENS),
            "sequence_count": len(tokens["sequence_ids"]),
            "frame_count": sum(len(tokens["calendar"][key]) for key in tokens["sequence_ids"]),
            "seconds": time.perf_counter() - started,
            "labels_opened": False,
        },
    )


def _valid_rows(rows: Sequence[Sequence[float]]) -> list[list[float]]:
    """Apply the same finite/nondegenerate filter as the cached proposal producer."""
    return [
        list(map(float, row))
        for row in rows
        if len(row) == 5
        and all(np.isfinite(float(value)) for value in row)
        and float(row[2]) > float(row[0])
        and float(row[3]) > float(row[1])
        and 0 <= float(row[4]) <= 1
    ]


def _nms(rows: Sequence[Sequence[float]], limit: int) -> list[list[float]]:
    selected: list[list[float]] = []
    for row in _valid_rows(rows):
        if len(selected) == limit:
            break
        if all(box_iou(tuple(row[:4]), tuple(old[:4])) < 0.6 for old in selected):
            selected.append(row)
    return selected


def _load_model(path: Path, device: torch.device) -> CenterDetector:
    model = CenterDetector().to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def predict(cache: Path, output: Path, device: torch.device) -> None:
    """Infer both networks and seal tracked outputs before opening references."""
    if output.exists():
        raise FileExistsError("choose a new temporal prediction directory")
    tokens = json.loads(TOKENS.read_text(encoding="utf-8"))
    frozen_model = _load_model(FROZEN_MODEL, device)
    candidate_model = _load_model(CANDIDATE_MODEL, device)
    calibration = json.loads(base.MODELS.read_text(encoding="utf-8"))["models"][base.HEAD]
    head = base.HeadRunner(base.HEAD, ROOT, "cpu")
    names = ("frozen_event", "combined_event_ceiling")
    frames: dict[str, dict[str, Any]] = {name: {} for name in names}
    proposal_counts = {name: 0 for name in names}
    timing: dict[str, Any] = {}
    torch.set_num_threads(2)
    with torch.inference_mode():
        for sequence_id in tokens["sequence_ids"]:
            with np.load(cache / f"{sequence_id}.npz") as values:
                images = torch.from_numpy(values["images"]).to(device).float() / 255.0
                batch = images.contiguous(memory_format=torch.channels_last)
                began = time.perf_counter()
                frozen = decode(frozen_model(batch))
                candidate = decode(candidate_model(batch))
                network_seconds = time.perf_counter() - began
                times = values["times"].tolist()
            trackers = {name: ScalarCostTracker(**TRACKER_CONFIG) for name in names}
            histories: dict[str, dict[str, Any]] = {name: {} for name in names}
            for name in names:
                frames[name][sequence_id] = {}
            replay_began = time.perf_counter()
            for step, (now, frozen_rows, candidate_rows) in enumerate(
                zip(times, frozen, candidate, strict=True)
            ):
                exact = _proposal_arms(
                    [], _valid_rows(frozen_rows), _valid_rows(candidate_rows)
                )
                arms = {name: exact[name] for name in names}
                for name, rows in arms.items():
                    observations = [
                        DetectionObservation(
                            detection_id=str(index),
                            class_name="object",
                            score=float(row[4]),
                            event_square=tuple(row[:4]),
                        )
                        for index, row in enumerate(rows)
                    ]
                    emitted = base._emit(
                        trackers[name].update(int(now), observations).assignments,
                        histories[name],
                        int(now),
                        head,
                        calibration,
                    )
                    if step >= 8:
                        frames[name][sequence_id][str(int(now))] = emitted
                        proposal_counts[name] += len(rows)
            timing[sequence_id] = {
                "two_network_seconds": network_seconds,
                "tracker_head_seconds": time.perf_counter() - replay_began,
            }
    output.mkdir(parents=True)
    predictions_path = output / "predictions.json"
    save_json(
        predictions_path,
        {
            "schema": "phase_ttc_event_detector_aug_temporal_predictions_v1",
            "schedule": tokens["calendar"],
            "frames": frames,
            "proposal_counts_scored_ticks": proposal_counts,
            "timing_by_sequence": timing,
            "configuration": {
                "proposal_function": "event_detector_aug.evaluate._proposal_arms",
                "control": "frozen_event_top32_score_order",
                "combined": "frozen_top16_plus_up_to16_candidate_iou_lt_0.6",
                "tracker": TRACKER_CONFIG,
                "head": base.HEAD,
                "calibration": "pilot12_isotonic",
            },
        },
    )
    save_json(
        output / "seal.json",
        {
            "schema": "phase_ttc_event_detector_aug_temporal_seal_v1",
            "predictions_sha256": sha256_file(predictions_path),
            "protocol_sha256": sha256_file(PROTOCOL),
            "runner_sha256": sha256_file(Path(__file__)),
            "tokens_sha256": sha256_file(TOKENS),
            "cache_receipt_sha256": sha256_file(cache / "receipt.json"),
            "frozen_model_sha256": sha256_file(FROZEN_MODEL),
            "candidate_model_sha256": sha256_file(CANDIDATE_MODEL),
            "calibration_models_sha256": sha256_file(base.MODELS),
            "geo_head_sha256": head.sha256,
            "references_opened": False,
        },
    )


def score(output: Path, cache: Path, garl_root: Path, report_directory: Path) -> None:
    """Verify the label-blind seal and score the fixed temporal panel."""
    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    head = base.HeadRunner(base.HEAD, ROOT, "cpu")
    expected_hashes = {
        "predictions_sha256": sha256_file(predictions_path),
        "protocol_sha256": sha256_file(PROTOCOL),
        "runner_sha256": sha256_file(Path(__file__)),
        "tokens_sha256": sha256_file(TOKENS),
        "cache_receipt_sha256": sha256_file(cache / "receipt.json"),
        "frozen_model_sha256": sha256_file(FROZEN_MODEL),
        "candidate_model_sha256": sha256_file(CANDIDATE_MODEL),
        "calibration_models_sha256": sha256_file(base.MODELS),
        "geo_head_sha256": head.sha256,
    }
    mismatches = {
        key: {"sealed": seal.get(key), "current": value}
        for key, value in expected_hashes.items()
        if seal.get(key) != value
    }
    if mismatches:
        raise ValueError(f"temporal seal mismatch: {mismatches}")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    schedule = {key: values[8:] for key, values in predictions["schedule"].items()}
    if sum(map(len, schedule.values())) != 160:
        raise ValueError("expected 160 temporal scored ticks")
    truth = pilot.references(garl_root, schedule)
    object_count = sum(len(rows) for times in truth.values() for rows in times.values())
    if object_count != 264:
        raise ValueError(f"expected 264 temporal objects, got {object_count}")
    arms = {}
    for name, frames in predictions["frames"].items():
        matched = _matched_predictions(frames, truth, 0.5)
        arms[name] = {
            "objects": object_count,
            "matched": len(matched),
            "valid_ttc": sum(
                row.get("ttc", {}).get(base.HEAD) is not None for row, _ in matched.values()
            ),
            "proposals": predictions["proposal_counts_scored_ticks"][name],
            "errors": base._bootstrap(base._error_rows(frames, truth)),
        }
    support = base._paired_support(
        predictions["frames"]["combined_event_ceiling"],
        predictions["frames"]["frozen_event"],
        truth,
    )
    timing_rows = list(predictions["timing_by_sequence"].values())
    results = {
        "schema": "phase_ttc_event_detector_aug_temporal_results_v1",
        "status": "complete_fixed_temporal_replication",
        "arms": arms,
        "support_combined_vs_frozen": support,
        "cost": {
            "two_network_seconds": sum(row["two_network_seconds"] for row in timing_rows),
            "tracker_head_seconds": sum(row["tracker_head_seconds"] for row in timing_rows),
            "scope": "320 cached rasters; two CPU networks plus replay, excludes raster extraction",
        },
        "lineage": {
            "predictions_sha256": sha256_file(predictions_path),
            "seal_sha256": sha256_file(seal_path),
            "protocol_sha256": sha256_file(PROTOCOL),
            "verified_inputs": expected_hashes,
        },
        "claim_boundary": "second fixed non-overlapping dev20 clip; development, not external",
    }
    save_json(report_directory / "TEMPORAL_RESULTS.json", results)
    paired = support["paired_mae"]
    frozen = arms["frozen_event"]
    combined = arms["combined_event_ceiling"]
    frozen_coverage = frozen["matched"] / frozen["objects"]
    combined_coverage = combined["matched"] / combined["objects"]
    matched_delta = combined["matched"] - frozen["matched"]
    valid_delta = combined["valid_ttc"] - frozen["valid_ttc"]
    mae_delta = float(paired["delta_mae_seconds"])
    mae_ci = list(map(float, paired["delta_mae_ci95_seconds"]))
    mae_conclusion = (
        "no es concluyente porque su IC95 cruza cero"
        if mae_ci[0] <= 0 <= mae_ci[1]
        else "es concluyente al 95% porque su IC95 no cruza cero"
    )
    lines = [
        "# Réplica temporal exacta del techo combinado",
        "",
        "Segundo clip dev20 fijado previamente, sin ajuste y sin solapamiento temporal. "
        "Los brazos llaman la misma función de propuestas que el primer panel.",
        "",
        "| Brazo | Propuestas | Localizados | TTC válido | MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, item in arms.items():
        lines.append(
            f"| {name} | {item['proposals']} | {item['matched']}/264 | "
            f"{item['valid_ttc']} | {item['errors']['calibrated_mae']['point_seconds']:.3f} s |"
        )
    lines += [
        "",
        f"Soporte común {support['common']}; ganado {support['gained']}, perdido "
        f"{support['lost']}. MAE pareado combinado/congelado "
        f"{paired.get('candidate_mae_seconds'):.3f}/{paired.get('baseline_mae_seconds'):.3f} s; "
        f"Δ {paired.get('delta_mae_seconds'):.3f} s "
        f"(IC95 {paired.get('delta_mae_ci95_seconds')}).",
        "",
        f"Coste CPU medido sobre caché: dos redes {results['cost']['two_network_seconds']:.3f} s; "
        f"tracker+cabeza {results['cost']['tracker_head_seconds']:.3f} s. La extracción de "
        "rasters se registra por separado en el receipt del caché.",
        "",
        f"La cobertura localizada cambia de {frozen_coverage:.1%} a "
        f"{combined_coverage:.1%} ({matched_delta:+d} objetos) y los TTC válidos de "
        f"{frozen['valid_ttc']} a {combined['valid_ttc']} ({valid_delta:+d}). El ΔMAE "
        f"común de {mae_delta:+.3f} s {mae_conclusion}. La réplica describe cobertura "
        "temporal y error común; no constituye validación externa.",
        "",
        "No se accedió a GT hasta después de sellar predicciones. Este panel sigue siendo "
        "desarrollo y no autoriza selección adicional.",
        "",
    ]
    (report_directory / "TEMPORAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "predict", "score"))
    parser.add_argument("--eap", type=Path, default=Path(r"E:\eAP_dataset"))
    parser.add_argument("--garl", type=Path, default=Path(r"E:\GarlTTC_dataset"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--report-dir", type=Path, default=PROTOCOL.parent)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        prepare(args.eap, args.cache)
    elif args.action == "predict":
        predict(args.cache, args.out, torch.device(args.device))
    else:
        score(args.out, args.cache, args.garl, args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
