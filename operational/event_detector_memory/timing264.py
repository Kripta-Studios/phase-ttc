"""Time one live three-arm replicate on the frozen temporal dev20 calendar."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from operational.event_detector226.native_raster import NativeRaster
from operational.event_detector_memory.timing import (
    ARMS,
    _gpu_snapshot,
    _load_models,
    _run_arm,
    _summarize_with_ci,
)
from operational.hybrid_latency.run import compare_emissions, sha256
from operational.variant_latency.run import HeadRunner

ROOT = Path(__file__).resolve().parents[2]


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Measure one independent 160-tick pass per arm without references."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.sequences != 20 or args.warmup != 8 or args.frames != 8:
        raise ValueError("sealed temporal measurement requires 20x(8 warmup+8 measured)")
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
    rows: dict[str, list[dict[str, Any]]] = {}
    emissions: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    with torch.inference_mode():
        for arm in ARMS:
            rows[arm], emissions[arm] = _run_arm(
                arm, args, tokens, detector, rasterizer, head, calibration
            )
    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))["frames"]
    parity = {
        arm: compare_emissions(emissions[arm], baseline[arm]) for arm in ARMS
    }
    gpu_after = _gpu_snapshot()
    return {
        "schema": "phase_ttc_event_memory_temporal_latency_v1",
        "status": "measured_exploratory_technical",
        "panel": "264",
        "gt_in_inference": False,
        "arms": list(ARMS),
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
        },
        "summary": {arm: _summarize_with_ci(rows[arm]) for arm in ARMS},
        "offline_emission_parity": parity,
        "emissions": emissions,
        "rows": rows,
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
        default=ROOT
        / "artifacts/sota_20261121/detector/track_followup_dev20_temporal/tokens.json",
    )
    result.add_argument(
        "--protocol",
        type=Path,
        default=ROOT / "docs/sota_20261121/event_detector_memory/TIMING264_PROTOCOL.md",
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
        / "artifacts/sota_20261121/event_detector_memory/panel264_blind/predictions.json",
    )
    result.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/sota_20261121/event_detector_memory/TIMING264_MEASUREMENT.json",
    )
    result.add_argument("--sequences", type=int, default=20)
    result.add_argument("--warmup", type=int, default=8)
    result.add_argument("--frames", type=int, default=8)
    return result


def main() -> int:
    args = parser().parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    seal = {
        "schema": "phase_ttc_event_memory_temporal_latency_seal_v1",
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
