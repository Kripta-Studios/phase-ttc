"""Time the three frozen event-memory emitters on the full dev20 calendar."""

# ruff: noqa: B023 -- timed callbacks are invoked synchronously in each tick.

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from e_jepa_ttc.data.eap import EAPEventReader  # noqa: E402
from e_jepa_ttc.detection.causal_tracker import DetectionObservation  # noqa: E402
from operational.detector.track_followup.run import TRACKER_CONFIG  # noqa: E402
from operational.event_detector226.evaluate import _emit  # noqa: E402
from operational.event_detector226.fast_tracker import ScalarCostTracker  # noqa: E402
from operational.event_detector226.native_raster import NativeRaster  # noqa: E402
from operational.event_detector226.train import CenterDetector  # noqa: E402
from operational.event_detector_memory.selection import (  # noqa: E402
    compete,
    corrected_memory_rows,
    dual_rows,
    memory_rows,
)
from operational.hybrid_latency.combined_event import (  # noqa: E402
    DualGraphDetector,
    valid_proposals,
)
from operational.hybrid_latency.run import (  # noqa: E402
    _measure,
    compare_emissions,
    sha256,
    summarize,
)
from operational.variant_latency.run import HeadRunner  # noqa: E402

ARMS = ("dual_16_16", "carry_previous", "event_corrected_previous")
LATIN_ORDERS = (
    ARMS,
    (ARMS[1], ARMS[2], ARMS[0]),
    (ARMS[2], ARMS[0], ARMS[1]),
)


def _gpu_snapshot() -> dict[str, Any]:
    query = (
        "index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,"
        "pstate,power.draw"
    )
    command = [
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    values = [value.strip() for value in result.stdout.strip().split(",")]
    fields = query.split(",")
    return dict(zip(fields, values, strict=True))


def _cluster_bootstrap_p95(
    rows: list[dict[str, Any]], field: str, *, seed: int = 7, draws: int = 10_000
) -> dict[str, Any]:
    """Bootstrap p95 by sequence rather than pretending ticks are independent."""
    by_sequence: dict[str, list[float]] = {}
    for row in rows:
        by_sequence.setdefault(str(row["sequence_id"]), []).append(float(row[field]))
    sequences = sorted(by_sequence)
    rng = np.random.default_rng(seed)
    values = np.empty(draws, dtype=np.float64)
    for draw in range(draws):
        sampled = rng.choice(sequences, size=len(sequences), replace=True)
        ticks = [value for sequence in sampled for value in by_sequence[str(sequence)]]
        values[draw] = np.percentile(ticks, 95)
    return {
        "seed": seed,
        "draws": draws,
        "unit": "sequence",
        "low": float(np.percentile(values, 2.5)),
        "high": float(np.percentile(values, 97.5)),
    }


def _summarize_with_ci(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = summarize(rows)
    result["cluster_bootstrap_p95_ci"] = {
        field: _cluster_bootstrap_p95(rows, field)
        for field in ("inputs_ready_to_emission_ms", "archive_to_emission_ms")
    }
    return result


def _select_arm(
    arm: str,
    frozen: list[list[float]],
    candidate: list[list[float]],
    previous_dual: list[list[float]],
    raster: np.ndarray,
) -> tuple[list[list[float]], list[list[float]]]:
    """Run only the frozen operations required by one selected arm."""
    current = dual_rows(frozen, candidate)
    if arm == "dual_16_16":
        return current, current
    if arm == "carry_previous":
        return compete(current, memory_rows(previous_dual)), current
    if arm == "event_corrected_previous":
        return compete(current, corrected_memory_rows(previous_dual, raster)), current
    raise ValueError(f"unknown arm: {arm}")


def _load_models(args: argparse.Namespace) -> DualGraphDetector:
    models = []
    for weights in (args.frozen_weights, args.candidate_weights):
        model = CenterDetector().eval().to("cuda", memory_format=torch.channels_last)
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cuda"))
        models.append(model)
    return DualGraphDetector(models[0], models[1])


def _run_arm(
    arm: str,
    args: argparse.Namespace,
    tokens: dict[str, Any],
    detector: DualGraphDetector,
    rasterizer: NativeRaster,
    head: HeadRunner,
    calibration: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, list[dict[str, Any]]]]]:
    rows: list[dict[str, Any]] = []
    emissions: dict[str, dict[str, list[dict[str, Any]]]] = {}
    ticks = args.warmup + args.frames
    for sequence in map(str, tokens["sequence_ids"][: args.sequences]):
        tracker = ScalarCostTracker(**TRACKER_CONFIG)
        histories: dict[str, Any] = {}
        previous_dual: list[list[float]] = []
        emissions[sequence] = {}
        calendar = tokens["calendar"][sequence][:ticks]
        with EAPEventReader(args.eap / "data/train" / sequence / "events.h5") as reader:
            for step, (now_value, end_value) in enumerate(calendar):
                now, end = int(now_value), int(end_value) // 1000 * 1000
                stages: dict[str, float] = {}
                archive_began = perf_counter_ns()
                packet = _measure(
                    "event_hdf5_read",
                    stages,
                    lambda end=end: reader.read_window(max(0, end - 40_000), end),
                )
                ready_began = perf_counter_ns()
                raster = _measure("shared_event_raster", stages, lambda: rasterizer(packet))
                input_uint8 = torch.from_numpy(raster).unsqueeze(0)
                frozen, candidate = _measure(
                    "dual_event_graph",
                    stages,
                    lambda: detector(input_uint8),
                    cuda=True,
                )
                frozen_valid = valid_proposals(frozen)
                candidate_valid = valid_proposals(candidate)
                proposals, current_dual = _measure(
                    "proposal_selection",
                    stages,
                    lambda: _select_arm(
                        arm,
                        frozen_valid, candidate_valid, previous_dual, raster
                    ),
                )
                previous_dual = current_dual
                observations = [
                    DetectionObservation(
                        detection_id=str(index),
                        class_name="object",
                        score=float(row[4]),
                        event_square=tuple(map(float, row[:4])),
                    )
                    for index, row in enumerate(proposals)
                ]
                update = _measure(
                    "persistent_tracking", stages, lambda: tracker.update(now, observations)
                )
                emitted = _measure(
                    "geometry_head",
                    stages,
                    lambda: _emit(
                        update.assignments, histories, now, head, calibration
                    ),
                )
                payload = _measure(
                    "json_serialization",
                    stages,
                    lambda: json.dumps(
                        emitted, allow_nan=False, separators=(",", ":")
                    ).encode(),
                )
                done = perf_counter_ns()
                row = {
                    "arm": arm,
                    "sequence_id": sequence,
                    "now_us": now,
                    "warmup": step < args.warmup,
                    "events": len(packet["x"]),
                    "invalid_frozen_proposals": len(frozen) - len(frozen_valid),
                    "invalid_candidate_proposals": len(candidate) - len(candidate_valid),
                    "proposals": len(proposals),
                    "emissions": len(emitted),
                    "serialized_bytes": len(payload),
                    "stages_ms": stages,
                    "inputs_ready_to_emission_ms": (done - ready_began) / 1e6,
                    "archive_to_emission_ms": (done - archive_began) / 1e6,
                }
                if step >= args.warmup:
                    rows.append(row)
                    emissions[sequence][str(now)] = emitted
                print(json.dumps(row), flush=True)
    return rows, emissions


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Measure all arms without opening reference labels."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if (
        args.sequences != 20
        or args.warmup != 8
        or args.frames != 8
        or args.replicates != 3
    ):
        raise ValueError(
            "sealed measurement requires 20 sequences, 8 warmup, 8 measured ticks "
            "and three counterbalanced replicates"
        )
    tokens = json.loads(args.tokens.read_text(encoding="utf-8"))
    started_at = datetime.now(UTC).isoformat()
    gpu_before = _gpu_snapshot()
    torch.set_num_threads(1)
    detector = _load_models(args)
    rasterizer = NativeRaster(args.raster_library, parallel=True)
    head = HeadRunner("GEO_LEARNED", ROOT, "cpu")
    calibration_path = ROOT / "docs/sota_20261121/detector_calibration/run/MODELS.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))["models"][
        "GEO_LEARNED"
    ]
    rows_by_replicate: dict[str, dict[str, list[dict[str, Any]]]] = {}
    emissions_by_arm: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    emission_repeat_equal: dict[str, dict[str, bool]] = {}
    with torch.inference_mode():
        for replicate, order in enumerate(LATIN_ORDERS):
            replicate_key = str(replicate)
            rows_by_replicate[replicate_key] = {}
            emission_repeat_equal[replicate_key] = {}
            for arm in order:
                rows, emitted = _run_arm(
                    arm, args, tokens, detector, rasterizer, head, calibration
                )
                rows_by_replicate[replicate_key][arm] = rows
                if arm not in emissions_by_arm:
                    emissions_by_arm[arm] = emitted
                    emission_repeat_equal[replicate_key][arm] = True
                else:
                    emission_repeat_equal[replicate_key][arm] = (
                        emitted == emissions_by_arm[arm]
                    )

    per_replicate_summary = {
        replicate: {
            arm: _summarize_with_ci(rows_by_replicate[replicate][arm]) for arm in ARMS
        }
        for replicate in rows_by_replicate
    }
    across_replicates = {}
    for arm in ARMS:
        across_replicates[arm] = {}
        for boundary in ("inputs_ready_to_emission_ms", "archive_to_emission_ms"):
            points = [
                float(per_replicate_summary[str(replicate)][arm][boundary]["p95"])
                for replicate in range(args.replicates)
            ]
            across_replicates[arm][boundary] = {
                "p95_points": points,
                "median_p95": float(np.median(points)),
                "minimum_p95": min(points),
                "maximum_p95": max(points),
            }

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    baseline_emissions = baseline["emissions"]
    gpu_after = _gpu_snapshot()
    return {
        "schema": "phase_ttc_event_memory_latency_v1",
        "status": "measured_exploratory_technical",
        "scientific_role": (
            "development-panel causal-memory trial; no confirmatory or production claim"
        ),
        "gt_in_inference": False,
        "arms": list(ARMS),
        "replicates": args.replicates,
        "execution_orders": [list(order) for order in LATIN_ORDERS],
        "population": {
            "sequence_ids": list(map(str, tokens["sequence_ids"][: args.sequences])),
            "warmup_per_sequence": args.warmup,
            "measured_per_sequence": args.frames,
            "measured_ticks_per_arm": args.sequences * args.frames,
            "references_opened": False,
        },
        "timing_boundary": {
            "inputs_ready_to_emission": "one causal event packet in RAM through JSON TTC",
            "archive_to_emission": "before event HDF5 read through JSON TTC",
            "percentiles": "direct whole-tick observations; stage percentiles not summed",
            "arm_passes": "one complete independent chronological pass per arm",
        },
        "summary": {
            "per_replicate": per_replicate_summary,
            "across_replicates": across_replicates,
        },
        "emission_repeat_exact_equal": emission_repeat_equal,
        "dual_baseline_parity": compare_emissions(
            emissions_by_arm["dual_16_16"], baseline_emissions
        ),
        "emissions": emissions_by_arm,
        "rows": rows_by_replicate,
        "environment": {
            "host": platform.node(),
            "os": platform.platform(),
            "python": sys.version,
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "cpu_threads": torch.get_num_threads(),
            "wall_clock_api": "time.perf_counter_ns",
            "started_at_utc": started_at,
            "ended_at_utc": datetime.now(UTC).isoformat(),
            "gpu_before": gpu_before,
            "gpu_after": gpu_after,
        },
        "inputs": {
            "tokens_path": str(args.tokens.resolve()),
            "tokens_sha256": sha256(args.tokens),
            "protocol_path": str(args.protocol.resolve()),
            "protocol_sha256": sha256(args.protocol),
            "frozen_weights_path": str(args.frozen_weights.resolve()),
            "frozen_weights_sha256": sha256(args.frozen_weights),
            "candidate_weights_path": str(args.candidate_weights.resolve()),
            "candidate_weights_sha256": sha256(args.candidate_weights),
            "calibration_path": str(calibration_path.resolve()),
            "calibration_sha256": sha256(calibration_path),
            "raster_library_path": str(args.raster_library.resolve()),
            "raster_library_sha256": sha256(args.raster_library),
            "baseline_path": str(args.baseline.resolve()),
            "baseline_sha256": sha256(args.baseline),
            "selection_sha256": sha256(
                ROOT / "operational/event_detector_memory/selection.py"
            ),
            "tracker_sha256": sha256(
                ROOT / "operational/event_detector226/fast_tracker.py"
            ),
            "runner_sha256": sha256(Path(__file__)),
        },
    }


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--eap", type=Path, default=Path(r"E:\eAP_dataset"))
    result.add_argument(
        "--tokens",
        type=Path,
        default=ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json",
    )
    result.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "docs/sota_20261121/event_detector_memory/TIMING_PROTOCOL.md",
    )
    result.add_argument(
        "--frozen-weights",
        type=Path,
        default=ROOT / "artifacts/sota_20261121/event_detector226/model.pt",
    )
    result.add_argument(
        "--candidate-weights",
        type=Path,
        default=ROOT / "artifacts/sota_20261121/event_detector_aug/model.pt",
    )
    result.add_argument(
        "--raster-library",
        type=Path,
        default=Path(r"E:\PHASE_TTC_EVENT226\raster_omp.dll"),
    )
    result.add_argument(
        "--baseline",
        type=Path,
        default=ROOT
        / "docs/sota_20261121/hybrid_latency/COMBINED_EVENT_OPTIMIZED_MEASUREMENT.json",
    )
    result.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/sota_20261121/event_detector_memory/TIMING_MEASUREMENT.json",
    )
    result.add_argument("--sequences", type=int, default=20)
    result.add_argument("--warmup", type=int, default=8)
    result.add_argument("--frames", type=int, default=8)
    result.add_argument("--replicates", type=int, default=3)
    return result


def main() -> int:
    args = parser().parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    seal = {
        "schema": "phase_ttc_event_memory_latency_seal_v1",
        "measurement_sha256": sha256(args.output),
        "runner_sha256": sha256(Path(__file__)),
        "selection_sha256": sha256(
            ROOT / "operational/event_detector_memory/selection.py"
        ),
        "protocol_sha256": sha256(args.protocol),
        "references_opened": False,
    }
    args.output.with_suffix(".seal.json").write_text(
        json.dumps(seal, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "summary": report["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
