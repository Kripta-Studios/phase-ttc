"""Resumable streaming replay and post-seal scoring for the WP7 motion control."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import psutil

from operational.detector.motion import (
    DEFAULT_MOTION_CONFIG,
    MotionConfig,
    coherent_motion_proposals,
    read_sealed_predictions,
    write_sealed_predictions,
)

if TYPE_CHECKING:
    from operational.variant_latency.run import HeadRunner


ROOT = Path(__file__).resolve().parents[2]
ARCHIVED_PILOT = ROOT / "docs/sota_20261121/per_object_events/predictions.json"
ARCHIVED_PILOT_SEAL = ROOT / "docs/sota_20261121/per_object_events/seal.json"
PROTOCOL = ROOT / "docs/sota_20261121/detector/motion/PROTOCOL.md"
ARMS = ("GEO_LEARNED", "GEO_ROBUST_AUG_CS")


def sha256_file(path: Path) -> str:
    """Hash a file without retaining it in memory."""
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


def prediction_contract(heads: Mapping[str, HeadRunner], config: MotionConfig) -> str:
    """Bind protocol, code, config, schedule source and frozen TTC heads."""
    payload = {
        "protocol_sha256": sha256_file(PROTOCOL),
        "motion_sha256": sha256_file(Path(__file__).with_name("motion.py")),
        "runner_sha256": sha256_file(Path(__file__)),
        "schedule_sha256": sha256_file(ARCHIVED_PILOT),
        "config": vars(config),
        "checkpoints": {name: heads[name].sha256 for name in ARMS},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def merge_sequence_receipts(
    directory: Path, sequence_ids: Sequence[str], *, contract: str
) -> dict[str, Any]:
    """Verify all per-sequence outputs before constructing a global prediction."""
    schedule: dict[str, Any] = {}
    frames: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    for sequence_id in sequence_ids:
        prediction_path = directory / f"{sequence_id}.predictions.json"
        receipt_path = directory / f"{sequence_id}.receipt.json"
        if not prediction_path.is_file() or not receipt_path.is_file():
            raise ValueError(f"missing sequence receipt: {sequence_id}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        if receipt.get("contract") != contract:
            raise ValueError(f"sequence contract mismatch: {sequence_id}")
        if sha256_file(prediction_path) != receipt.get("predictions_sha256"):
            raise ValueError(f"sequence prediction hash mismatch: {sequence_id}")
        payload = json.loads(prediction_path.read_text(encoding="utf-8"))
        if payload.get("sequence_id") != sequence_id:
            raise ValueError(f"sequence identity mismatch: {sequence_id}")
        schedule[sequence_id] = payload["schedule"]
        frames[sequence_id] = payload["frames"]
        timings[sequence_id] = payload["timing"]
    return {"schedule": schedule, "frames": frames, "timing_by_sequence": timings}


def paired_sequence_bootstrap(
    motion: Mapping[str, tuple[int, int]],
    baseline: Mapping[str, tuple[int, int]],
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    """Bootstrap paired coverage with sequence as the resampling unit."""
    names = sorted(motion)
    if set(names) != set(baseline) or not names:
        raise ValueError("paired bootstrap requires identical non-empty sequence IDs")

    def coverage(values: Mapping[str, tuple[int, int]], selected: Sequence[str]) -> float:
        numerator = sum(values[name][0] for name in selected)
        denominator = sum(values[name][1] for name in selected)
        return numerator / denominator if denominator else 0.0

    point = 100 * (coverage(motion, names) - coverage(baseline, names))
    rng = np.random.default_rng(seed)
    samples = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        selected = [names[i] for i in rng.integers(0, len(names), len(names))]
        samples[index] = 100 * (coverage(motion, selected) - coverage(baseline, selected))
    return {
        "point_percentage_points": float(point),
        "ci95_percentage_points": [float(v) for v in np.quantile(samples, [0.025, 0.975])],
        "unit": "sequence",
        "replicates": replicates,
        "seed": seed,
    }


def _activity_map(integral: np.ndarray, grid_size: int) -> np.ndarray:
    counts = np.diff(np.diff(integral[::grid_size, ::grid_size], axis=0), axis=1)
    return np.log1p(counts).astype(np.float32, copy=False)


def predict_one_sequence(
    raw: Path,
    sequence_id: str,
    clip: list[list[int]],
    heads: Mapping[str, HeadRunner],
    config: MotionConfig,
) -> dict[str, Any]:
    """Stream exactly one sequence and retain only bounded causal histories."""
    from e_jepa_ttc.data.eap import EAPEventReader
    from e_jepa_ttc.detection.causal_tracker import (
        CausalMultiObjectTracker,
        DetectionObservation,
    )
    from operational import per_object_events as pilot
    from operational.saturation_scale import content_scale as cs

    reader = EAPEventReader(raw / "data/train" / sequence_id / "events.h5")
    tracker = CausalMultiObjectTracker()
    histories: dict[str, dict[int, pilot.Box]] = {}
    integrals: dict[int, np.ndarray] = {}
    maps: deque[np.ndarray] = deque(maxlen=config.history_maps)
    frames: dict[str, Any] = {}
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    elapsed = 0.0
    reader.open()
    try:
        for step, pair in enumerate(clip):
            now, event_end = map(int, pair)
            event_end = event_end // 1000 * 1000
            began = time.perf_counter()
            packet = reader.read_window(event_end - cs.TAU_US, event_end)
            integral = cs.integral_image(packet["x"], packet["y"])
            integrals[now] = integral
            integrals.pop(now - 7 * pilot.STEP, None)
            maps.append(_activity_map(integral, config.grid_size))
            boxes = coherent_motion_proposals(tuple(maps), config)
            observations = [
                DetectionObservation(str(index), "coherent_motion", 1.0, box)
                for index, box in enumerate(boxes)
            ]
            assignments = tracker.update(now, observations).assignments
            predictions = []
            for assignment in assignments:
                track = assignment.track.track_id
                box = [float(value) for value in assignment.detection.event_square]
                history = histories.setdefault(track, {})
                history[now] = box
                if step >= pilot.WARMUP:
                    ttc = (
                        pilot.predict_heads(dict(heads), history, now, integrals)
                        if assignment.phase_admissible
                        else {}
                    )
                    predictions.append({"id": track, "box": list(box), "ttc": ttc})
            if step >= pilot.WARMUP:
                frames[str(now)] = predictions
            elapsed += time.perf_counter() - began
            peak_rss = max(peak_rss, process.memory_info().rss)
    finally:
        reader.close()
    return {
        "sequence_id": sequence_id,
        "schedule": clip,
        "frames": frames,
        "timing": {
            "elapsed_seconds": elapsed,
            "scored_instants": len(frames),
            "peak_rss_bytes": peak_rss,
        },
    }


def predict(raw: Path, output: Path) -> None:
    """Resume per-sequence prediction; seal globally only after all twelve finish."""
    import torch

    from operational.variant_latency.run import HeadRunner

    getattr(torch, "set_num_threads")(1)  # noqa: B009 - broken local torch stubs
    archived = json.loads(ARCHIVED_PILOT.read_text(encoding="utf-8"))
    schedule = archived["schedule"]
    heads = {name: HeadRunner(name, ROOT, "cpu") for name in ARMS}
    config = DEFAULT_MOTION_CONFIG
    contract = prediction_contract(heads, config)
    sequence_directory = output / "sequences"
    sequence_directory.mkdir(parents=True, exist_ok=True)
    for sequence_id in sorted(schedule):
        prediction_path = sequence_directory / f"{sequence_id}.predictions.json"
        receipt_path = sequence_directory / f"{sequence_id}.receipt.json"
        if prediction_path.exists() and receipt_path.exists():
            merge_sequence_receipts(sequence_directory, (sequence_id,), contract=contract)
            print(f"{sequence_id}: verified existing receipt", flush=True)
            continue
        if prediction_path.exists() or receipt_path.exists():
            raise ValueError(f"partial unsealed sequence output: {sequence_id}")
        payload = predict_one_sequence(raw, sequence_id, schedule[sequence_id], heads, config)
        save_json(prediction_path, payload)
        save_json(
            receipt_path,
            {
                "artifact_type": "phase_ttc_wp7_motion_sequence_receipt_v1",
                "sequence_id": sequence_id,
                "predictions_sha256": sha256_file(prediction_path),
                "contract": contract,
                "labels_opened": False,
            },
        )
        print(f"{sequence_id}: predicted and receipted", flush=True)
    combined = merge_sequence_receipts(sequence_directory, sorted(schedule), contract=contract)
    combined["metadata"] = {
        "contract": contract,
        "checkpoints": {name: heads[name].sha256 for name in ARMS},
        "archived_schedule_sha256": sha256_file(ARCHIVED_PILOT),
        "labels_opened": False,
    }
    prediction_path = output / "predictions.json"
    seal_path = output / "seal.json"
    if prediction_path.exists() or seal_path.exists():
        raise FileExistsError("global prediction or seal already exists")
    write_sealed_predictions(
        prediction_path,
        seal_path,
        combined,
        protocol_sha256=sha256_file(PROTOCOL),
        config=config,
    )
    receipt = json.loads(seal_path.read_text(encoding="utf-8"))
    receipt["contract"] = contract
    receipt["schedule_sha256"] = sha256_file(ARCHIVED_PILOT)
    receipt["runner_sha256"] = sha256_file(Path(__file__))
    receipt["checkpoints"] = {name: heads[name].sha256 for name in ARMS}
    save_json(seal_path, receipt)
    print(f"global seal: {sha256_file(prediction_path)}", flush=True)


def _sequence_counts(
    frames: Mapping[str, Any], truth: Mapping[str, Any], threshold: float, arm: str | None = None
) -> dict[str, tuple[int, int]]:
    from operational import per_object_events as pilot

    values = {}
    for sequence_id in sorted(truth):
        result = pilot.score(
            {sequence_id: frames[sequence_id]}, {sequence_id: truth[sequence_id]}, threshold
        )
        numerator = result["matched"] if arm is None else result["arms"][arm]["with_ttc"]
        values[sequence_id] = (int(numerator), int(result["objects"]))
    return values


def _report(results: Mapping[str, Any]) -> str:
    lines = [
        "# WP7 paso 1 · Resultado del control de movimiento local coherente",
        "",
        "Generado desde `RESULTS.json`. TRAIN40 piloto es desarrollo expuesto; las ocho "
        "secuencias reservadas no se abrieron.",
        "",
        "| IoU | Brazo | Propuestas | Localizadas | Cobertura | TTC GEO | TTC CS |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for threshold in ("0.5", "0.3"):
        for name in ("motion", "pilot"):
            row = results["scores"][threshold][name]
            lines.append(
                f"| {threshold} | {name} | {row['proposals']} | {row['matched']}/"
                f"{row['objects']} | {100 * row['matched'] / row['objects']:.2f}% | "
                f"{row['arms']['GEO_LEARNED']['with_ttc']} | "
                f"{row['arms']['GEO_ROBUST_AUG_CS']['with_ttc']} |"
            )
    lines += ["", "## Diferencias pareadas por secuencia", ""]
    for threshold, block in results["paired_bootstrap"].items():
        delta = block["spatial"]
        lines.append(
            f"- IoU {threshold}: {delta['point_percentage_points']:.2f} pp "
            f"[IC95% {delta['ci95_percentage_points'][0]:.2f}, "
            f"{delta['ci95_percentage_points'][1]:.2f}]."
        )
    lines += [
        "",
        "## Integridad",
        "",
        f"- Predicciones: `{results['prediction_sha256']}`.",
        "- Sello, protocolo, código, configuración, calendario, IDs y checkpoints se "
        "verificaron antes de cargar referencias.",
        "- No hubo entrenamiento, GPU ni copias de medios.",
        "",
    ]
    return "\n".join(lines)


def score(output: Path, garl: Path, report_directory: Path) -> None:
    """Verify every frozen contract before opening references and scoring."""
    from operational import per_object_events as pilot
    from operational.variant_latency.run import HeadRunner

    prediction_path = output / "predictions.json"
    seal_path = output / "seal.json"
    protocol_sha256 = sha256_file(PROTOCOL)
    archived_seal = json.loads(ARCHIVED_PILOT_SEAL.read_text(encoding="utf-8"))
    if sha256_file(ARCHIVED_PILOT) != archived_seal["sha256"]:
        raise ValueError("archived pilot prediction seal mismatch")
    archived = json.loads(ARCHIVED_PILOT.read_text(encoding="utf-8"))
    label_free_run = json.loads(prediction_path.read_text(encoding="utf-8"))
    if label_free_run["schedule"] != archived["schedule"]:
        raise ValueError("motion and pilot IDs or calendars differ")
    heads = {name: HeadRunner(name, ROOT, "cpu") for name in ARMS}
    expected_contract = prediction_contract(heads, DEFAULT_MOTION_CONFIG)
    receipt = json.loads(seal_path.read_text(encoding="utf-8"))
    if receipt.get("contract") != expected_contract:
        raise ValueError("global prediction contract mismatch")
    if receipt.get("runner_sha256") != sha256_file(Path(__file__)):
        raise ValueError("runner seal mismatch")
    if receipt.get("schedule_sha256") != sha256_file(ARCHIVED_PILOT):
        raise ValueError("schedule seal mismatch")
    if receipt.get("checkpoints") != {name: heads[name].sha256 for name in ARMS}:
        raise ValueError("checkpoint seal mismatch")

    def references() -> pilot.Frames:
        schedule = json.loads(prediction_path.read_text(encoding="utf-8"))["schedule"]
        return pilot.references(garl, schedule)

    run, truth = read_sealed_predictions(
        prediction_path,
        seal_path,
        references,
        expected_protocol_sha256=protocol_sha256,
        expected_config=DEFAULT_MOTION_CONFIG,
    )

    scores: dict[str, Any] = {}
    bootstraps: dict[str, Any] = {}
    for threshold in (0.5, 0.3):
        key = str(threshold)
        scores[key] = {
            "motion": pilot.score(run["frames"], truth, threshold),
            "pilot": pilot.score(archived["frames"], truth, threshold),
        }
        bootstraps[key] = {
            "spatial": paired_sequence_bootstrap(
                _sequence_counts(run["frames"], truth, threshold),
                _sequence_counts(archived["frames"], truth, threshold),
                seed=20261128,
                replicates=10_000,
            ),
            "ttc": {
                arm: paired_sequence_bootstrap(
                    _sequence_counts(run["frames"], truth, threshold, arm),
                    _sequence_counts(archived["frames"], truth, threshold, arm),
                    seed=20261128,
                    replicates=10_000,
                )
                for arm in ARMS
            },
        }
    results = {
        "artifact_type": "phase_ttc_wp7_motion_results_v1",
        "status": "complete_development_exposed",
        "prediction_sha256": sha256_file(prediction_path),
        "protocol_sha256": protocol_sha256,
        "scores": scores,
        "paired_bootstrap": bootstraps,
        "timing_by_sequence": run["timing_by_sequence"],
        "claim_boundary": "TRAIN40 pilot development only; not an independent cohort",
        "reserved_block_opened": False,
    }
    save_json(report_directory / "RESULTS.json", results)
    (report_directory / "REPORT.md").write_text(_report(results), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Run prediction or the later post-seal scoring process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--garl", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--report-dir", type=Path, default=ROOT / "docs/sota_20261121/detector/motion"
    )
    args = parser.parse_args(argv)
    if args.action == "predict":
        predict(args.raw, args.out)
    else:
        score(args.out, args.garl, args.report_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

