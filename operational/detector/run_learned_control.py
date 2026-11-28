"""Frozen learned-detector control on the already exposed pilot calendar."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from operational.detector.run_motion import (
    ARCHIVED_PILOT,
    ARCHIVED_PILOT_SEAL,
    ARMS,
    _sequence_counts,
    paired_sequence_bootstrap,
    save_json,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/sota_20261121/detector/learned_control/PROTOCOL.md"
TOKENS = ROOT / "artifacts/sota_20261121/detector/learned_control/tokens.json"
INFERENCE = ROOT / "artifacts/sota_20261121/detector/learned_control/inference.json"
CHECKPOINT_SHA256 = "dc0ce304ad1c8a791ef66395be85b09f22526bc11a834472dcb18ce16384e338"
EXPOSED = {"qGsgzl4Q8B", "nRcwUlHyAd", "JaGC4Q9pgU", "2Y46OkK3ff"}
MAX_REGIONS = 32


def _contract(heads: Mapping[str, Any]) -> dict[str, Any]:
    inference = json.loads(INFERENCE.read_text(encoding="utf-8"))
    return {
        "protocol_sha256": sha256_file(PROTOCOL),
        "runner_sha256": sha256_file(Path(__file__)),
        "schedule_sha256": sha256_file(ARCHIVED_PILOT),
        "tokens_sha256": sha256_file(TOKENS),
        "inference_sha256": sha256_file(INFERENCE),
        "inference_source_sha256": inference["inference_source_sha256"],
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "head_checkpoints": {name: heads[name].sha256 for name in ARMS},
        "maximum_regions": MAX_REGIONS,
        "ranking": "score_desc_then_serialized_geometry",
    }


def _box_key(prediction: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        -float(prediction["score"]),
        str(prediction["class_name"]),
        *map(float, prediction["translation_m"]),
        *map(float, prediction["size_lwh_m"]),
        float(prediction["yaw_rad"]),
    )


def select_projected(
    predictions: Sequence[Mapping[str, Any]], intrinsic: object, transform: object
) -> list[tuple[Mapping[str, Any], tuple[float, float, float, float]]]:
    """Rank predictions, project valid cuboids and enforce the exact top-32 budget."""
    from e_jepa_ttc.data.eap import project_box_3d_to_event

    selected = []
    for prediction in sorted(predictions, key=_box_key):
        box_3d = [
            *map(float, prediction["translation_m"]),
            *map(float, prediction["size_lwh_m"]),
            float(prediction["yaw_rad"]),
        ]
        try:
            _, square, _, _ = project_box_3d_to_event(box_3d, intrinsic, transform)
        except ValueError:
            continue
        selected.append((prediction, square))
        if len(selected) == MAX_REGIONS:
            break
    return selected


def predict(raw: Path, eap: Path, output: Path) -> None:
    """Adapt the sealed label-free cuboids to causal tracks and frozen TTC heads."""
    import torch

    from e_jepa_ttc.data.eap import EAPEventReader
    from e_jepa_ttc.detection.causal_tracker import CausalMultiObjectTracker, DetectionObservation
    from operational import per_object_events as pilot
    from operational.saturation_scale import content_scale as cs
    from operational.variant_latency.run import HeadRunner

    torch.set_num_threads(1)  # type: ignore[attr-defined]
    archived = json.loads(ARCHIVED_PILOT.read_text(encoding="utf-8"))
    schedule = archived["schedule"]
    token_manifest = json.loads(TOKENS.read_text(encoding="utf-8"))
    if token_manifest["calendar"] != schedule or set(schedule) & EXPOSED:
        raise ValueError("token calendar differs or contains checkpoint-exposed sequences")
    if token_manifest.get("reserved_overlap") != []:
        raise ValueError("reserved population overlap")
    inference = json.loads(INFERENCE.read_text(encoding="utf-8"))
    if inference["checkpoint_sha256"] != CHECKPOINT_SHA256:
        raise ValueError("checkpoint hash mismatch")
    if inference["sample_tokens"] != token_manifest["sample_tokens"]:
        raise ValueError("inference token population mismatch")
    media = pd.read_parquet(
        eap / "data/train.parquet",
        columns=["sample_token", "sequence_id", "K_event", "T_event_ego"],
    ).set_index("sample_token")
    token_iter = iter(token_manifest["sample_tokens"])
    heads = {name: HeadRunner(name, ROOT, "cpu") for name in ARMS}
    frames: dict[str, Any] = {}
    timing: dict[str, Any] = {}
    total_invalid = 0
    for sequence_id in sorted(schedule):
        reader = EAPEventReader(raw / "data/train" / sequence_id / "events.h5")
        tracker = CausalMultiObjectTracker()
        histories: dict[str, dict[int, pilot.Box]] = {}
        integrals: dict[int, np.ndarray] = {}
        frames[sequence_id] = {}
        began = time.perf_counter()
        emitted = invalid = 0
        reader.open()
        try:
            for step, (now, event_end) in enumerate(schedule[sequence_id]):
                token = next(token_iter)
                if not token.startswith(sequence_id + ":"):
                    raise ValueError("token order differs from calendar")
                row = media.loc[token]
                chosen = select_projected(
                    inference["predictions"][token], row.K_event, row.T_event_ego
                )
                invalid += len(inference["predictions"][token]) - len(chosen)
                emitted += len(chosen)
                observations = [
                    DetectionObservation(
                        str(index), str(prediction["class_name"]), float(prediction["score"]), box
                    )
                    for index, (prediction, box) in enumerate(chosen)
                ]
                assignments = tracker.update(int(now), observations).assignments
                end = int(event_end) // 1000 * 1000
                packet = reader.read_window(end - cs.TAU_US, end)
                integral = cs.integral_image(packet["x"], packet["y"])
                integrals[int(now)] = integral
                integrals.pop(int(now) - 7 * pilot.STEP, None)
                current = []
                for assignment in assignments:
                    track = assignment.track.track_id
                    box = [float(value) for value in assignment.detection.event_square]
                    history = histories.setdefault(track, {})
                    history[int(now)] = box
                    if step >= pilot.WARMUP:
                        ttc = (
                            pilot.predict_heads(heads, history, int(now), integrals)
                            if assignment.phase_admissible
                            else {}
                        )
                        current.append({"id": track, "box": box, "ttc": ttc})
                if step >= pilot.WARMUP:
                    frames[sequence_id][str(now)] = current
        finally:
            reader.close()
        total_invalid += invalid
        timing[sequence_id] = {
            "elapsed_seconds": time.perf_counter() - began,
            "projected_regions": emitted,
            "discarded_or_beyond_top32": invalid,
        }
    try:
        next(token_iter)
    except StopIteration:
        pass
    else:
        raise ValueError("unused inference tokens")
    payload = {
        "schedule": schedule,
        "frames": frames,
        "timing_by_sequence": timing,
        "adapter_diagnostics": {"discarded_or_beyond_top32": total_invalid},
    }
    output.mkdir(parents=True, exist_ok=True)
    prediction_path, seal_path = output / "predictions.json", output / "seal.json"
    if prediction_path.exists() or seal_path.exists():
        raise FileExistsError("prediction evidence already exists")
    save_json(prediction_path, payload)
    contract = _contract(heads)
    save_json(
        seal_path,
        {
            "artifact_type": "phase_ttc_wp7_learned_control_seal_v1",
            "predictions_sha256": sha256_file(prediction_path),
            "contract": contract,
            "labels_opened": False,
        },
    )
    print(f"sealed {sha256_file(prediction_path)}", flush=True)


def score(output: Path, garl: Path, report_directory: Path) -> None:
    """Verify the complete frozen contract, then and only then load references."""
    from operational import per_object_events as pilot
    from operational.variant_latency.run import HeadRunner

    prediction_path, seal_path = output / "predictions.json", output / "seal.json"
    archived_seal = json.loads(ARCHIVED_PILOT_SEAL.read_text(encoding="utf-8"))
    if sha256_file(ARCHIVED_PILOT) != archived_seal["sha256"]:
        raise ValueError("archived pilot seal mismatch")
    run = json.loads(prediction_path.read_text(encoding="utf-8"))
    archived = json.loads(ARCHIVED_PILOT.read_text(encoding="utf-8"))
    motion_path = ROOT / "artifacts/sota_20261121/detector/motion/predictions.json"
    motion_seal = ROOT / "artifacts/sota_20261121/detector/motion/seal.json"
    motion = json.loads(motion_path.read_text(encoding="utf-8"))
    if run["schedule"] != archived["schedule"] or run["schedule"] != motion["schedule"]:
        raise ValueError("three-arm calendars differ")
    heads = {name: HeadRunner(name, ROOT, "cpu") for name in ARMS}
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal.get("predictions_sha256") != sha256_file(prediction_path):
        raise ValueError("prediction seal mismatch")
    if seal.get("contract") != _contract(heads):
        raise ValueError("learned-control contract mismatch")
    if json.loads(motion_seal.read_text(encoding="utf-8"))["predictions_sha256"] != sha256_file(
        motion_path
    ):
        raise ValueError("motion prediction seal mismatch")
    truth = pilot.references(garl, run["schedule"])
    scores: dict[str, Any] = {}
    bootstraps: dict[str, Any] = {}
    for threshold in (0.5, 0.3):
        key = str(threshold)
        arms = {"learned": run["frames"], "motion": motion["frames"], "pilot": archived["frames"]}
        scores[key] = {name: pilot.score(value, truth, threshold) for name, value in arms.items()}
        bootstraps[key] = {
            baseline: paired_sequence_bootstrap(
                _sequence_counts(run["frames"], truth, threshold),
                _sequence_counts(arms[baseline], truth, threshold),
                seed=20261128,
                replicates=10_000,
            )
            for baseline in ("motion", "pilot")
        }
    inference = json.loads(INFERENCE.read_text(encoding="utf-8"))
    results = {
        "artifact_type": "phase_ttc_wp7_learned_control_results_v1",
        "status": "complete_checkpoint_unseen_dev12_descriptive",
        "prediction_sha256": sha256_file(prediction_path),
        "inference_sha256": sha256_file(INFERENCE),
        "protocol_sha256": sha256_file(PROTOCOL),
        "scores": scores,
        "paired_bootstrap": bootstraps,
        "inference_cost": {
            "samples": len(inference["sample_tokens"]),
            "loop_seconds": inference["inference_loop_seconds"],
            "forward_seconds_median": inference["forward_seconds_median"],
            "peak_allocated_bytes": inference["peak_allocated_bytes"],
            "peak_reserved_bytes": inference["peak_reserved_bytes"],
            "device": inference["device"],
            "checkpoint_bytes": 498531791,
        },
        "claim_boundary": "checkpoint-unseen dev12 only; historically exposed; not OOF32",
        "reserved_block_opened": False,
    }
    save_json(report_directory / "RESULTS.json", results)
    lines = [
        "# WP7 · Control técnico del detector aprendido",
        "",
        "Control descriptivo sobre las 12 secuencias del piloto no vistas por este checkpoint. "
        "Son desarrollo históricamente expuesto: **no es OOF32** y no se abrió la reserva.",
        "",
        "| IoU | Brazo | Propuestas | Localizadas | Cobertura | TTC GEO | TTC CS |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for threshold in ("0.5", "0.3"):
        for name in ("learned", "motion", "pilot"):
            row = scores[threshold][name]
            coverage = 100 * row["matched"] / row["objects"]
            geo = row["arms"]["GEO_LEARNED"]["with_ttc"]
            cs_count = row["arms"]["GEO_ROBUST_AUG_CS"]["with_ttc"]
            lines.append(
                f"| {threshold} | {name} | {row['proposals']} | "
                f"{row['matched']}/{row['objects']} | {coverage:.2f}% | {geo} | {cs_count} |"
            )
    loop_seconds = inference["inference_loop_seconds"]
    forward_ms = 1000 * inference["forward_seconds_median"]
    reserved_mib = inference["peak_reserved_bytes"] / 2**20
    lines += [
        "",
        "## Coste observado",
        "",
        f"- 192 imágenes, {loop_seconds:.1f} s de bucle GPU; mediana forward "
        f"{forward_ms:.1f} ms/imagen.",
        f"- VRAM reservada pico: {reserved_mib:.1f} MiB; checkpoint: 498.5 MB.",
        "- Un proceso, sin entrenamiento ni copias adicionales de medios.",
        "",
        "## Integridad",
        "",
        f"- Predicciones adaptadas: `{sha256_file(prediction_path)}`.",
        f"- Inferencia label-free: `{sha256_file(INFERENCE)}`.",
        "- Protocolo, código, configuración, checkpoint, calendario, tokens, calibración, "
        "RGB y cabezas TTC quedaron ligados al sello antes de cargar referencias.",
        "",
    ]
    (report_directory / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--eap", type=Path, required=True)
    parser.add_argument("--garl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--report-dir", type=Path, default=ROOT / "docs/sota_20261121/detector/learned_control"
    )
    args = parser.parse_args(argv)
    if args.action == "predict":
        predict(args.raw, args.eap, args.out)
    else:
        score(args.out, args.garl, args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
