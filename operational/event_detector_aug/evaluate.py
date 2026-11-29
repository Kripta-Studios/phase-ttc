"""Produce, seal, and score the preregistered event-detector diversity arms."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from e_jepa_ttc.detection.causal_tracker import DetectionObservation, box_iou
from operational import per_object_events as pilot
from operational.detector.run_learned_control import select_projected
from operational.detector.track_followup.run import TRACKER_CONFIG, _matched_predictions
from operational.detector.track_followup_dev20.run import save_json, sha256_file
from operational.event_detector226 import evaluate as base
from operational.event_detector226.fast_tracker import ScalarCostTracker

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/sota_20261121/event_detector_aug/PROTOCOL.md"
FROZEN = ROOT / "artifacts/sota_20261121/event_detector226/proposals.json"
CANDIDATE = ROOT / "artifacts/sota_20261121/event_detector_aug/proposals.json"
TRAINING = ROOT / "artifacts/sota_20261121/event_detector_aug/training.json"
MODEL = ROOT / "artifacts/sota_20261121/event_detector_aug/model.pt"


def _add_nonredundant(
    selected: list[list[float]], candidates: Sequence[Sequence[float]], limit: int
) -> list[list[float]]:
    added = 0
    for row in base._event_rows(candidates):
        if added == limit or len(selected) == 32:
            break
        if all(box_iou(tuple(row[:4]), tuple(old[:4])) < 0.6 for old in selected):
            selected.append(row)
            added += 1
    return selected


def _proposal_arms(
    mono: Sequence[tuple[Mapping[str, Any], tuple[float, float, float, float]]],
    frozen: Sequence[Sequence[float]],
    candidate: Sequence[Sequence[float]],
) -> dict[str, list[list[float]]]:
    mono_rows = [[*map(float, box), float(prediction["score"])] for prediction, box in mono]
    combined_event = list(base._event_rows(frozen, limit=16))
    _add_nonredundant(combined_event, candidate, 16)
    combined_hybrid = list(mono_rows[:16])
    _add_nonredundant(combined_hybrid, frozen, 8)
    _add_nonredundant(combined_hybrid, candidate, 8)
    return {
        "monodgp": mono_rows[:32],
        "frozen_event": base._event_rows(frozen),
        "aug_event": base._event_rows(candidate),
        "frozen_hybrid": base._hybrid_rows(mono, frozen),
        "aug_hybrid": base._hybrid_rows(mono, candidate),
        "combined_event_ceiling": combined_event,
        "combined_hybrid_ceiling": combined_hybrid,
    }


def predict(eap_root: Path, output: Path) -> None:
    """Seal all label-free arms before reference access."""
    from operational.detector.track_followup_dev20 import run as dev20

    if output.exists():
        raise FileExistsError("choose a new detector-augmentation prediction directory")
    tokens = json.loads(base.TOKENS.read_text(encoding="utf-8"))
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    candidate = json.loads(CANDIDATE.read_text(encoding="utf-8"))
    mono_predictions, inference_hashes = dev20._load_inference_reports(tokens)
    expected_sequences = set(tokens["sequence_ids"])
    if set(frozen) != expected_sequences or set(candidate) != expected_sequences:
        raise ValueError("proposal sequence population differs from sealed calendar")
    for sequence_id, calendar in tokens["calendar"].items():
        expected_times = {str(int(item[0])) for item in calendar}
        if (
            set(frozen[sequence_id]) != expected_times
            or set(candidate[sequence_id]) != expected_times
        ):
            raise ValueError(f"proposal calendar differs for {sequence_id}")
    media = pd.read_parquet(
        eap_root / "data/train.parquet",
        columns=["sample_token", "sequence_id", "K_event", "T_event_ego"],
        filters=[("sequence_id", "in", tokens["sequence_ids"])],
    ).set_index("sample_token")
    calibration = json.loads(base.MODELS.read_text(encoding="utf-8"))["models"][base.HEAD]
    head = base.HeadRunner(base.HEAD, ROOT, "cpu")
    token_iterator = iter(tokens["sample_tokens"])
    names = (
        "monodgp",
        "frozen_event",
        "aug_event",
        "frozen_hybrid",
        "aug_hybrid",
        "combined_event_ceiling",
        "combined_hybrid_ceiling",
    )
    frames: dict[str, dict[str, Any]] = {name: {} for name in names}
    proposal_counts = {name: 0 for name in names}
    timing: dict[str, Any] = {}
    torch.set_num_threads(1)
    for sequence_id in tokens["sequence_ids"]:
        trackers = {name: ScalarCostTracker(**TRACKER_CONFIG) for name in names}
        histories: dict[str, dict[str, Any]] = {name: {} for name in names}
        for name in names:
            frames[name][sequence_id] = {}
        began = time.perf_counter()
        for step, (now_value, _) in enumerate(tokens["calendar"][sequence_id]):
            now = int(now_value)
            token = next(token_iterator)
            row = media.loc[token]
            mono = select_projected(mono_predictions[token], row.K_event, row.T_event_ego)
            frozen_rows = frozen[sequence_id][str(now)]
            candidate_rows = candidate[sequence_id][str(now)]
            arms = _proposal_arms(mono, frozen_rows, candidate_rows)
            for name, values in arms.items():
                observations = [
                    DetectionObservation(
                        detection_id=str(index),
                        class_name="object",
                        score=float(value[4]),
                        event_square=tuple(value[:4]),
                    )
                    for index, value in enumerate(values)
                ]
                emitted = base._emit(
                    trackers[name].update(now, observations).assignments,
                    histories[name],
                    now,
                    head,
                    calibration,
                )
                if step >= 8:
                    frames[name][sequence_id][str(now)] = emitted
                    proposal_counts[name] += len(values)
        timing[sequence_id] = {"replay_seconds": time.perf_counter() - began}
    try:
        next(token_iterator)
    except StopIteration:
        pass
    else:
        raise ValueError("unused MonoDGP token")
    output.mkdir(parents=True)
    predictions_path = output / "predictions.json"
    save_json(
        predictions_path,
        {
            "schema": "phase_ttc_event_detector_aug_prediction_arms_v1",
            "schedule": tokens["calendar"],
            "frames": frames,
            "proposal_counts_scored_ticks": proposal_counts,
            "timing_by_sequence": timing,
            "configuration": {
                "protocol": str(PROTOCOL.relative_to(ROOT)),
                "tracker": TRACKER_CONFIG,
                "head": base.HEAD,
                "calibration": "pilot12_isotonic",
            },
        },
    )
    save_json(
        output / "seal.json",
        {
            "schema": "phase_ttc_event_detector_aug_prediction_seal_v1",
            "predictions_sha256": sha256_file(predictions_path),
            "protocol_sha256": sha256_file(PROTOCOL),
            "runner_sha256": sha256_file(Path(__file__)),
            "frozen_proposals_sha256": sha256_file(FROZEN),
            "candidate_proposals_sha256": sha256_file(CANDIDATE),
            "candidate_training_sha256": sha256_file(TRAINING),
            "candidate_model_sha256": sha256_file(MODEL),
            "tokens_sha256": sha256_file(base.TOKENS),
            "monodgp_inference_sha256": dict(sorted(inference_hashes.items())),
            "references_opened": False,
        },
    )


def _scored_schedule(predictions: Mapping[str, Any]) -> dict[str, list[Any]]:
    schedule = {key: list(values[8:]) for key, values in predictions["schedule"].items()}
    if sum(map(len, schedule.values())) != 160:
        raise ValueError("expected exactly 160 scored ticks")
    return schedule


def score(output: Path, garl_root: Path, report_directory: Path) -> None:
    """Score only after checking the pre-reference seal."""
    predictions_path, seal_path = output / "predictions.json", output / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal["predictions_sha256"] != sha256_file(predictions_path):
        raise ValueError("prediction seal mismatch")
    predictions = json.loads(predictions_path.read_text(encoding="utf-8"))
    truth = pilot.references(garl_root, _scored_schedule(predictions))
    objects = sum(len(rows) for times in truth.values() for rows in times.values())
    if objects != 226:
        raise ValueError(f"expected 226 objects, got {objects}")
    arms = {}
    for name, frames in predictions["frames"].items():
        matched = _matched_predictions(frames, truth, 0.5)
        arms[name] = {
            "objects": objects,
            "instants": sum(len(values) for values in frames.values()),
            "proposals": predictions["proposal_counts_scored_ticks"][name],
            "matched": len(matched),
            "valid_ttc": sum(
                prediction.get("ttc", {}).get(base.HEAD) is not None
                for prediction, _ in matched.values()
            ),
            "errors": base._bootstrap(base._error_rows(frames, truth)),
        }
    controls = {
        "aug_event_vs_frozen_event": ("aug_event", "frozen_event"),
        "aug_hybrid_vs_frozen_hybrid": ("aug_hybrid", "frozen_hybrid"),
        "combined_event_ceiling_vs_frozen_event": ("combined_event_ceiling", "frozen_event"),
        "combined_hybrid_ceiling_vs_frozen_hybrid": (
            "combined_hybrid_ceiling",
            "frozen_hybrid",
        ),
    }
    support = {
        name: base._paired_support(
            predictions["frames"][candidate], predictions["frames"][control], truth
        )
        for name, (candidate, control) in controls.items()
    }
    results = {
        "schema": "phase_ttc_event_detector_aug_results_v1",
        "status": "complete_development_exposed_no_selection",
        "arms": arms,
        "support": support,
        "lineage": {
            "predictions_sha256": sha256_file(predictions_path),
            "seal_sha256": sha256_file(seal_path),
            "protocol_sha256": sha256_file(PROTOCOL),
            "scorer_sha256": sha256_file(Path(__file__)),
            "frozen_proposals_sha256": seal["frozen_proposals_sha256"],
            "candidate_proposals_sha256": seal["candidate_proposals_sha256"],
            "candidate_training_sha256": seal["candidate_training_sha256"],
            "candidate_model_sha256": seal["candidate_model_sha256"],
        },
        "decision": {
            "replace_frozen_detector": False,
            "reason": (
                "the preregistered candidate loses coverage alone and in the hybrid; "
                "combined arms show complementarity but do not justify selection on dev20"
            ),
        },
        "claim_boundary": (
            "dev20 is an exposed development panel; no checkpoint or method selection was made"
        ),
    }
    report_directory.mkdir(parents=True, exist_ok=True)
    save_json(report_directory / "RESULTS.json", results)
    lines = [
        "# Diversidad geométrica del detector · panel 226",
        "",
        "Resultado del método prerregistrado; dev20 es desarrollo expuesto y no se usó "
        "para selección.",
        "",
        "| Brazo | Propuestas | Localizados | TTC válido | Error firmado | MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, item in arms.items():
        signed = item["errors"]["calibrated_signed"]["point_seconds"]
        mae = item["errors"]["calibrated_mae"]["point_seconds"]
        lines.append(
            f"| {name} | {item['proposals']} | {item['matched']}/226 | "
            f"{item['valid_ttc']} | {signed:.3f} s | {mae:.3f} s |"
        )
    lines += ["", "## Soporte común y controles", ""]
    for name, item in support.items():
        paired = item["paired_mae"]
        lines.append(
            f"- `{name}`: común {item['common']}, ganado {item['gained']}, perdido "
            f"{item['lost']}; MAE pareado {paired.get('candidate_mae_seconds')}/"
            f"{paired.get('baseline_mae_seconds')} s; Δ {paired.get('delta_mae_seconds')} s "
            f"(IC95 {paired.get('delta_mae_ci95_seconds')})."
        )
    lines += [
        "",
        "Los brazos `combined_*_ceiling` son techos diagnósticos fijados, no candidatos "
        "seleccionados ni ofertas de producción. Los IC remuestrean secuencias completas.",
        "",
        "## Decisión",
        "",
        "No sustituir el detector congelado. La variante pierde cobertura aislada y en el "
        "híbrido. El techo confirma complementariedad geométrica, pero el techo híbrido "
        "empeora el MAE común y dev20 no puede usarse para seleccionar una mezcla posterior.",
        "",
    ]
    (report_directory / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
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
