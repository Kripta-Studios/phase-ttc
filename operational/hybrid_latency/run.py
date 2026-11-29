"""Measure the frozen 24 MonoDGP + up-to-8 event proposal service.

The benchmark executes both producers on the same chronological query tick,
fuses their *live* proposals, updates one persistent tracker, evaluates the
frozen geometry head, and serializes the emission.  End-to-end percentiles are
computed from per-tick wall-clock observations; stage percentiles are never
added together.
"""

# ruff: noqa: B023, E501 -- timed callbacks execute synchronously in their loop tick.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import perf_counter_ns
from typing import Any, TypeVar

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]

from smoke_monodgp_portable import build_detector  # noqa: E402

from e_jepa_ttc.data.eap import EAPEventReader, project_box_3d_to_event  # noqa: E402
from e_jepa_ttc.detection.causal_tracker import DetectionObservation, box_iou  # noqa: E402
from operational.detector.run_learned_control import select_projected  # noqa: E402
from operational.detector.track_followup.run import TRACKER_CONFIG  # noqa: E402
from operational.event_detector226.cuda_graph import GraphDetector  # noqa: E402
from operational.event_detector226.evaluate import _emit  # noqa: E402
from operational.event_detector226.native_raster import NativeRaster  # noqa: E402
from operational.event_detector226.train import CenterDetector  # noqa: E402
from operational.event_detector226.vector_tracker import VectorCostTracker  # noqa: E402
from operational.latency20.run import (  # noqa: E402
    LabelBlindRGB,
    decode_selected,
    preprocess,
)
from operational.variant_latency.run import HeadRunner  # noqa: E402

T = TypeVar("T")


def sha256(path: Path) -> str:
    """Hash an immutable input or source file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: Sequence[float], q: float) -> float:
    """Return a deterministic linear percentile."""
    return float(np.percentile(np.asarray(values, np.float64), q, method="linear"))


def hybrid_rows(
    rgb: Sequence[Sequence[float]], event: Sequence[Sequence[float]]
) -> list[list[float]]:
    """Apply the preregistered top-24 plus non-overlapping up-to-8 rule."""
    selected = [list(map(float, row)) for row in rgb[:24]]
    if any(len(row) != 5 for row in selected):
        raise ValueError("RGB proposals must be xyxy+score rows")
    added = 0
    for raw in event:
        if added == 8 or len(selected) == 32:
            break
        row = list(map(float, raw))
        if len(row) != 5 or not all(math.isfinite(value) for value in row):
            raise ValueError("event proposals must be finite xyxy+score rows")
        box = tuple(row[:4])
        if row[2] <= row[0] or row[3] <= row[1]:
            continue
        if all(box_iou(box, tuple(existing[:4])) < 0.6 for existing in selected):
            selected.append(row)
            added += 1
    return selected


def project_rows(
    predictions: Sequence[Mapping[str, object]],
    intrinsic: np.ndarray,
    transform: np.ndarray,
) -> list[list[float]]:
    """Project ranked MonoDGP cuboids and retain the first 32 valid boxes."""
    rows: list[list[float]] = []
    for prediction in predictions:
        cuboid = [
            *map(float, prediction["translation_m"]),  # type: ignore[arg-type]
            *map(float, prediction["size_lwh_m"]),  # type: ignore[arg-type]
            float(prediction["yaw_rad"]),
        ]
        try:
            _, square, _, _ = project_box_3d_to_event(cuboid, intrinsic, transform)
        except ValueError:
            continue
        rows.append([*map(float, square), float(prediction["score"])])
        if len(rows) == 32:
            break
    return rows


def _measure(
    name: str, stages: dict[str, float], function: Callable[[], T], *, cuda: bool = False
) -> T:
    if cuda:
        torch.cuda.synchronize()
    began = perf_counter_ns()
    value = function()
    if cuda:
        torch.cuda.synchronize()
    stages[name] = (perf_counter_ns() - began) / 1e6
    return value


def _distribution(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, float]:
    values = [float(row[field]) for row in rows]
    return {
        "p50": float(statistics.median(values)),
        "p95": percentile(values, 95),
        "maximum": max(values),
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize direct observations, never sums of stage percentiles."""
    if not rows:
        raise ValueError("no measured rows")
    stages = sorted(rows[0]["stages_ms"])
    return {
        "measured_ticks": len(rows),
        "archive_to_emission_ms": _distribution(rows, "archive_to_emission_ms"),
        "inputs_ready_to_emission_ms": _distribution(rows, "inputs_ready_to_emission_ms"),
        "stages_ms_diagnostic_only_not_additive": {
            stage: {
                "p50": float(statistics.median(row["stages_ms"][stage] for row in rows)),
                "p95": percentile([row["stages_ms"][stage] for row in rows], 95),
            }
            for stage in stages
        },
    }


def _proposal_differences(
    actual: Sequence[Sequence[float]], expected: Sequence[Sequence[float]]
) -> dict[str, Any]:
    """Compare proposal sets by one-to-one geometry, robust to tied peak order."""
    count = min(len(actual), len(expected))
    corner_differences: list[float] = []
    score_differences: list[float] = []
    if count:
        left, right = np.asarray(actual, float), np.asarray(expected, float)
        distance = np.max(np.abs(left[:, None, :4] - right[None, :, :4]), axis=-1)
        rows, columns = linear_sum_assignment(distance)
        corner_differences = distance[rows, columns].tolist()
        score_differences = np.abs(left[rows, 4] - right[columns, 4]).tolist()
    return {
        "actual_count": len(actual),
        "expected_count": len(expected),
        "paired_rows": count,
        "maximum_corner_discrepancy_pixels": max(corner_differences, default=0.0),
        "over_one_pixel": int(np.sum(np.asarray(corner_differences) > 1.0)),
        "maximum_score_abs_difference": max(score_differences, default=0.0),
    }


def compare_emissions(
    actual: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    expected: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
) -> dict[str, Any]:
    """Compare emissions geometrically without assuming identical track IDs."""
    box_errors: list[float] = []
    ttc_errors: list[float] = []
    availability = 0
    count_disagreements = 0
    ticks = 0
    for sequence, frames in actual.items():
        for now, emitted in frames.items():
            ticks += 1
            frozen = expected[sequence][now]
            if len(emitted) != len(frozen):
                count_disagreements += 1
            if not emitted or not frozen:
                continue
            left = np.asarray([row["box"] for row in emitted], dtype=float)
            right = np.asarray([row["box"] for row in frozen], dtype=float)
            distance = np.max(np.abs(left[:, None] - right[None]), axis=-1)
            r, c = linear_sum_assignment(distance)
            box_errors.extend(distance[r, c].tolist())
            for i, j in zip(r, c, strict=True):
                a = emitted[int(i)].get("ttc", {}).get("GEO_LEARNED")
                b = frozen[int(j)].get("ttc", {}).get("GEO_LEARNED")
                if (a is None) != (b is None):
                    availability += 1
                elif a is not None:
                    ttc_errors.append(abs(float(a) - float(b)))
    return {
        "ticks_compared": ticks,
        "emission_count_disagreements": count_disagreements,
        "paired_emissions": len(box_errors),
        "maximum_corner_discrepancy_pixels": max(box_errors, default=0.0),
        "over_one_pixel": int(np.sum(np.asarray(box_errors) > 1.0)),
        "ttc_availability_disagreements": availability,
        "maximum_ttc_discrepancy_seconds": max(ttc_errors, default=0.0),
    }


def _load_frozen_mono(sequence: str) -> Mapping[str, Sequence[Mapping[str, Any]]]:
    path = ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/inference_sequences" / f"{sequence}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["predictions"]


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the joint producer and return its auditable report."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    manifest = json.loads(args.tokens.read_text(encoding="utf-8"))
    sequences = list(map(str, manifest["sequence_ids"][: args.sequences]))
    selected_tokens = [
        token
        for token in map(str, manifest["sample_tokens"])
        if token.split(":", 1)[0] in sequences
    ]
    expected_ticks = args.warmup + args.frames
    if any(len(manifest["calendar"][sequence]) < expected_ticks for sequence in sequences):
        raise ValueError("calendar lacks requested warm-up and measured ticks")
    selected_tokens = [
        token
        for sequence in sequences
        for token in selected_tokens
        if token.startswith(sequence + ":")
    ]
    selected_tokens = [
        token
        for sequence in sequences
        for token in [item for item in selected_tokens if item.startswith(sequence + ":")][
            :expected_ticks
        ]
    ]

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = args.profile == "frozen_fp32"

    checkpoint = torch.load(args.rgb_checkpoint, map_location="cpu", weights_only=True, mmap=True)
    group_num = int(checkpoint.get("config", {}).get("group_num", 11))
    has_velocity = any(str(key).startswith("velocity_embed.") for key in checkpoint["model"])
    rgb_model, _, rgb_config = build_detector(
        args.rgb_source, group_num=group_num, predict_velocity=has_velocity
    )
    rgb_model.load_state_dict(checkpoint["model"], strict=True)
    rgb_model.eval().requires_grad_(False)
    del checkpoint

    event_model = CenterDetector().eval().to("cuda", memory_format=torch.channels_last)
    event_model.load_state_dict(torch.load(args.event_weights, weights_only=True, map_location="cuda"))
    event_graph = GraphDetector(event_model)
    rasterizer = NativeRaster(args.raster_library, parallel=True)
    head = HeadRunner("GEO_LEARNED", ROOT, "cpu")
    calibration_path = ROOT / "docs/sota_20261121/detector_calibration/run/MODELS.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))["models"]["GEO_LEARNED"]
    frozen_event = json.loads(args.event_proposals.read_text(encoding="utf-8"))
    frozen_predictions_payload = json.loads(args.frozen_predictions.read_text(encoding="utf-8"))
    frozen_hybrid = frozen_predictions_payload["frames"]["hybrid"]
    frozen_mono = {sequence: _load_frozen_mono(sequence) for sequence in sequences}

    reader = LabelBlindRGB(args.eap, selected_tokens)
    rows: list[dict[str, Any]] = []
    recorded: dict[str, dict[str, Sequence[Mapping[str, Any]]]] = {}
    parity: list[dict[str, Any]] = []
    token_position = 0
    try:
        with torch.inference_mode():
            for sequence in sequences:
                tracker = VectorCostTracker(**TRACKER_CONFIG)
                histories: dict[str, Any] = {}
                recorded[sequence] = {}
                calendar = manifest["calendar"][sequence][:expected_ticks]
                with EAPEventReader(args.eap / "data/train" / sequence / "events.h5") as event_reader:
                    for step, (now_value, end_value) in enumerate(calendar):
                        now, end = int(now_value), int(end_value) // 1000 * 1000
                        stages: dict[str, float] = {}
                        archive_began = perf_counter_ns()
                        rgb, intrinsic, transform, exposure, token = _measure(
                            "rgb_tar_decode", stages, lambda: reader.read(token_position)
                        )
                        packet = _measure(
                            "event_hdf5_read",
                            stages,
                            lambda: event_reader.read_window(max(0, end - 40_000), end),
                        )
                        token_position += 1
                        ready_began = perf_counter_ns()
                        image, calibration_tensor, size = _measure(
                            "rgb_preprocess",
                            stages,
                            lambda: preprocess(rgb, intrinsic, args.width, args.height),
                        )
                        gpu_inputs = _measure(
                            "rgb_host_to_device",
                            stages,
                            lambda: (
                                image.unsqueeze(0).cuda(),
                                calibration_tensor.unsqueeze(0).cuda(),
                                size.unsqueeze(0).cuda(),
                            ),
                            cuda=True,
                        )
                        with torch.autocast(
                            "cuda",
                            dtype=torch.bfloat16,
                            enabled=args.profile == "bf16_exploratory",
                        ):
                            rgb_outputs = _measure(
                                "rgb_monodgp",
                                stages,
                                lambda: rgb_model(gpu_inputs[0], gpu_inputs[1], None, gpu_inputs[2]),
                                cuda=True,
                            )
                        decoded = _measure(
                            "rgb_decode",
                            stages,
                            lambda: decode_selected(
                                rgb_outputs, calibration_tensor, transform, size, topk=50
                            ),
                            cuda=True,
                        )
                        online_rgb = _measure(
                            "rgb_project",
                            stages,
                            lambda: project_rows(decoded, intrinsic, transform),
                        )
                        event_image = _measure(
                            "event_raster", stages, lambda: rasterizer(packet)
                        )
                        event_peaks = _measure(
                            "event_detector_graph",
                            stages,
                            lambda: event_graph(torch.from_numpy(event_image).unsqueeze(0)),
                            cuda=True,
                        )
                        proposals = _measure(
                            "fusion_24_plus_8",
                            stages,
                            lambda: hybrid_rows(online_rgb, event_peaks),
                        )
                        observations = [
                            DetectionObservation(
                                detection_id=str(index),
                                class_name="object",
                                score=float(value[4]),
                                event_square=tuple(map(float, value[:4])),
                            )
                            for index, value in enumerate(proposals)
                        ]
                        update = _measure(
                            "persistent_tracking", stages, lambda: tracker.update(now, observations)
                        )
                        emitted = _measure(
                            "geometry_head", stages, lambda: _emit(update.assignments, histories, now, head, calibration)
                        )
                        payload = _measure(
                            "json_serialization",
                            stages,
                            lambda: json.dumps(emitted, allow_nan=False, separators=(",", ":")).encode(),
                        )
                        done = perf_counter_ns()

                        cached_predictions = frozen_mono[sequence][token]
                        cached_pairs = select_projected(cached_predictions, intrinsic, transform)
                        cached_rgb = [
                            [*map(float, box), float(prediction["score"])]
                            for prediction, box in cached_pairs
                        ]
                        cached_event = frozen_event[sequence][str(now)]
                        cached_hybrid = hybrid_rows(cached_rgb, cached_event)
                        parity.append(
                            {
                                "sequence_id": sequence,
                                "now_us": now,
                                "measured": step >= args.warmup,
                                "rgb": _proposal_differences(online_rgb, cached_rgb),
                                "event": _proposal_differences(event_peaks, cached_event),
                                "hybrid": _proposal_differences(proposals, cached_hybrid),
                            }
                        )
                        row = {
                            "sequence_id": sequence,
                            "token": token,
                            "now_us": now,
                            "event_end_us": end,
                            "rgb_exposure_end_us": exposure,
                            "warmup": step < args.warmup,
                            "events": len(packet["x"]),
                            "rgb_proposals": len(online_rgb),
                            "event_proposals": len(event_peaks),
                            "hybrid_proposals": len(proposals),
                            "event_proposals_added": max(0, len(proposals) - min(24, len(online_rgb))),
                            "emissions": len(emitted),
                            "serialized_bytes": len(payload),
                            "stages_ms": stages,
                            "inputs_ready_to_emission_ms": (done - ready_began) / 1e6,
                            "archive_to_emission_ms": (done - archive_began) / 1e6,
                        }
                        if step >= args.warmup:
                            rows.append(row)
                            recorded[sequence][str(now)] = emitted
                        print(json.dumps(row), flush=True)
    finally:
        reader.close()

    measured_parity = [row for row in parity if row["measured"]]
    proposal_parity = {
        branch: {
            "ticks": len(measured_parity),
            "count_disagreements": sum(
                row[branch]["actual_count"] != row[branch]["expected_count"]
                for row in measured_parity
            ),
            "maximum_corner_discrepancy_pixels": max(
                (row[branch]["maximum_corner_discrepancy_pixels"] for row in measured_parity),
                default=0.0,
            ),
            "over_one_pixel": sum(row[branch]["over_one_pixel"] for row in measured_parity),
        }
        for branch in ("rgb", "event", "hybrid")
    }
    report = {
        "schema": "phase_ttc_online_hybrid_latency_v1",
        "status": "measured_pilot" if len(sequences) < len(manifest["sequence_ids"]) else "measured_panel",
        "producer": "live_MonoDGP_top24_plus_live_event_top8_iou_lt_0.6",
        "population": {
            "frozen_panel": "dev20_226_objects",
            "sequence_ids": sequences,
            "sequence_count": len(sequences),
            "warmup_per_sequence": args.warmup,
            "measured_per_sequence": args.frames,
            "labels_opened": False,
            "reference_objects_opened": False,
        },
        "timing_boundary": {
            "archive_to_emission": "before RGB tar/JPEG and event HDF5 reads through serialized joint TTC bytes",
            "inputs_ready_to_emission": "decoded RGB ndarray plus causal event packet in RAM through serialized joint TTC bytes",
            "physical_sensor_excluded": True,
            "startup_and_model_load_excluded": True,
            "percentile_policy": "direct per-tick end-to-end observations; stage percentiles are diagnostic and are not summed",
        },
        "summary": summarize(rows),
        "proposal_parity_against_frozen_producers": proposal_parity,
        "emission_parity_against_frozen_hybrid": compare_emissions(recorded, frozen_hybrid),
        "rows": rows,
        "parity_rows_all_ticks": parity,
        "environment": {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "cudnn": torch.backends.cudnn.version(),
            "platform": platform.platform(),
            "cpu_threads": torch.get_num_threads(),
        },
        "configuration": {
            "batch_size": 1,
            "rgb_profile": args.profile,
            "cuda_matmul_tf32": False,
            "cudnn_tf32": args.profile == "frozen_fp32",
            "rgb_hw": [args.height, args.width],
            "event_window_us": 40_000,
            "event_graph": True,
            "event_native_parallel_raster": True,
            "tracker": "VectorCostTracker_frozen_config",
            "head": "GEO_LEARNED_full_frozen_model_plus_isotonic_calibration",
        },
        "inputs": {
            "tokens": {"path": str(args.tokens.resolve()), "sha256": sha256(args.tokens)},
            "rgb_checkpoint": {"path": str(args.rgb_checkpoint.resolve()), "sha256": sha256(args.rgb_checkpoint)},
            "rgb_source": str(args.rgb_source.resolve()),
            "event_weights": {"path": str(args.event_weights.resolve()), "sha256": sha256(args.event_weights)},
            "event_proposals": {"path": str(args.event_proposals.resolve()), "sha256": sha256(args.event_proposals)},
            "frozen_predictions": {"path": str(args.frozen_predictions.resolve()), "sha256": sha256(args.frozen_predictions)},
            "raster_library": {"path": str(args.raster_library.resolve()), "sha256": sha256(args.raster_library)},
            "calibration": {"path": str(calibration_path.resolve()), "sha256": sha256(calibration_path)},
            "geometry_head_sha256": head.sha256,
            "rgb_model_config": rgb_config,
        },
        "sources": {
            path.relative_to(ROOT).as_posix(): sha256(path)
            for path in [
                Path(__file__),
                ROOT / "operational/latency20/run.py",
                ROOT / "operational/event_detector226/evaluate.py",
                ROOT / "operational/event_detector226/cuda_graph.py",
                ROOT / "operational/event_detector226/native_raster.py",
                ROOT / "operational/event_detector226/vector_tracker.py",
            ]
        },
    }
    return report


def parser() -> argparse.ArgumentParser:
    """Build the reproduction CLI."""
    latency = json.loads((ROOT / "artifacts/latency20/bf16.json").read_text(encoding="utf-8"))
    rgb = latency["inputs"]
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--eap", type=Path, default=Path(r"E:\eAP_dataset"))
    result.add_argument("--tokens", type=Path, default=ROOT / "artifacts/sota_20261121/detector/track_followup_dev20/tokens.json")
    result.add_argument("--rgb-checkpoint", type=Path, default=Path(rgb["checkpoint"]))
    result.add_argument("--rgb-source", type=Path, default=Path(rgb["source_root"]))
    result.add_argument("--event-weights", type=Path, default=ROOT / "artifacts/sota_20261121/event_detector226/model.pt")
    result.add_argument("--event-proposals", type=Path, default=ROOT / "artifacts/sota_20261121/event_detector226/proposals.json")
    result.add_argument("--frozen-predictions", type=Path, default=ROOT / "artifacts/sota_20261121/event_detector226/evaluation/predictions.json")
    result.add_argument("--raster-library", type=Path, default=Path(r"E:\PHASE_TTC_EVENT226\raster_omp.dll"))
    result.add_argument("--output", type=Path, default=ROOT / "artifacts/hybrid_latency/pilot.json")
    result.add_argument("--sequences", type=int, default=1)
    result.add_argument("--warmup", type=int, default=8)
    result.add_argument("--frames", type=int, default=8)
    result.add_argument("--width", type=int, default=640)
    result.add_argument("--height", type=int, default=384)
    result.add_argument(
        "--profile", choices=("frozen_fp32", "bf16_exploratory"), default="frozen_fp32"
    )
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

