"""Time the exploratory two-network combined-event ceiling on frozen dev20 ticks."""

# ruff: noqa: B023 -- timing callbacks are invoked synchronously within each tick.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from e_jepa_ttc.data.eap import EAPEventReader  # noqa: E402
from e_jepa_ttc.detection.causal_tracker import DetectionObservation  # noqa: E402
from operational.detector.track_followup.run import TRACKER_CONFIG  # noqa: E402
from operational.event_detector226.cuda_graph import GraphDetector  # noqa: E402
from operational.event_detector226.evaluate import _emit  # noqa: E402
from operational.event_detector226.native_raster import NativeRaster  # noqa: E402
from operational.event_detector226.train import CenterDetector, decode  # noqa: E402
from operational.event_detector226.vector_tracker import VectorCostTracker  # noqa: E402
from operational.event_detector_aug.evaluate import _proposal_arms  # noqa: E402
from operational.hybrid_latency.run import (  # noqa: E402
    _measure,
    _proposal_differences,
    compare_emissions,
    sha256,
    summarize,
)
from operational.variant_latency.run import HeadRunner  # noqa: E402


class DualGraphDetector:
    """Replay two frozen detectors from one copied raster and one CUDA graph."""

    def __init__(self, first: CenterDetector, second: CenterDetector) -> None:
        self.input = torch.zeros((1, 2, 180, 320), device="cuda", dtype=torch.uint8)
        self.graph = torch.cuda.CUDAGraph()
        initial = torch.cuda.current_stream()
        warm = torch.cuda.Stream()
        warm.wait_stream(initial)

        def forward() -> tuple[torch.Tensor, torch.Tensor]:
            image = (self.input.float() / 255).contiguous(
                memory_format=torch.channels_last
            )
            from operational.event_detector226.cuda_graph import proposal_tensor

            return proposal_tensor(first(image)), proposal_tensor(second(image))

        with torch.cuda.stream(warm):
            for _ in range(3):
                forward()
        initial.wait_stream(warm)
        with torch.cuda.graph(self.graph):
            self.first, self.second = forward()

    def __call__(self, image: torch.Tensor) -> tuple[list[list[float]], list[list[float]]]:
        self.input.copy_(image)
        self.graph.replay()
        packed = torch.stack((self.first[0], self.second[0])).cpu().tolist()
        return packed[0], packed[1]


def valid_proposals(rows: list[list[float]]) -> list[list[float]]:
    """Apply the deployed event-service validity gate before deterministic fusion."""
    return [
        row
        for row in rows
        if len(row) == 5
        and row[2] > row[0]
        and row[3] > row[1]
        and 0.0 <= row[4] <= 1.0
    ]


def combined_rows_vectorized(
    frozen: list[list[float]], candidate: list[list[float]]
) -> list[list[float]]:
    """Preserve the sequential 16+16 rule with precomputed vector IoUs."""
    selected = [list(map(float, row)) for row in frozen[:16]]
    candidates = [list(map(float, row)) for row in candidate[:32]]
    if not candidates or len(selected) == 32:
        return selected
    all_boxes = np.asarray([row[:4] for row in [*selected, *candidates]], np.float64)
    left = all_boxes[:, None]
    right = all_boxes[None]
    width = np.maximum(
        0.0,
        np.minimum(left[..., 2], right[..., 2])
        - np.maximum(left[..., 0], right[..., 0]),
    )
    height = np.maximum(
        0.0,
        np.minimum(left[..., 3], right[..., 3])
        - np.maximum(left[..., 1], right[..., 1]),
    )
    intersection = width * height
    area = (all_boxes[:, 2] - all_boxes[:, 0]) * (all_boxes[:, 3] - all_boxes[:, 1])
    iou = intersection / np.maximum(area[:, None] + area[None] - intersection, 1e-12)
    accepted_indices = list(range(len(selected)))
    for offset, row in enumerate(candidates, start=len(selected)):
        if len(accepted_indices) == 32 or len(accepted_indices) - len(selected) == 16:
            break
        if bool(np.all(iou[offset, accepted_indices] < 0.6)):
            selected.append(row)
            accepted_indices.append(offset)
    return selected


def run(args: argparse.Namespace) -> dict:
    """Execute two live event networks on one raster without reference access."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    tokens = json.loads(args.tokens.read_text(encoding="utf-8"))
    sequences = list(map(str, tokens["sequence_ids"][: args.sequences]))
    ticks = args.warmup + args.frames
    if args.sequences < 3 or args.frames < 8:
        raise ValueError("technical coverage requires at least three sequences and eight ticks")

    torch.set_num_threads(1)
    models = []
    graphs = []
    for weights in (args.frozen_weights, args.candidate_weights):
        model = CenterDetector().eval().to("cuda", memory_format=torch.channels_last)
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cuda"))
        models.append(model)
        if args.execution == "graph":
            graphs.append(GraphDetector(model))
    dual_graph = (
        DualGraphDetector(models[0], models[1]) if args.execution == "dual_graph" else None
    )
    rasterizer = NativeRaster(args.raster_library, parallel=True)
    tracker_head = HeadRunner("GEO_LEARNED", ROOT, "cpu")
    calibration_path = ROOT / "docs/sota_20261121/detector_calibration/run/MODELS.json"
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))["models"][
        "GEO_LEARNED"
    ]
    cached_frozen = json.loads(args.frozen_proposals.read_text(encoding="utf-8"))
    cached_candidate = json.loads(args.candidate_proposals.read_text(encoding="utf-8"))
    frozen_predictions = json.loads(args.frozen_predictions.read_text(encoding="utf-8"))[
        "frames"
    ]["combined_event_ceiling"]

    rows = []
    parity_rows = []
    emitted_by_sequence = {}
    with torch.inference_mode():
        for sequence in sequences:
            tracker = VectorCostTracker(**TRACKER_CONFIG)
            histories = {}
            emitted_by_sequence[sequence] = {}
            calendar = tokens["calendar"][sequence][:ticks]
            with EAPEventReader(args.eap / "data/train" / sequence / "events.h5") as reader:
                for step, (now_value, end_value) in enumerate(calendar):
                    now, end = int(now_value), int(end_value) // 1000 * 1000
                    stages = {}
                    archive_began = perf_counter_ns()
                    packet = _measure(
                        "event_hdf5_read",
                        stages,
                        lambda end=end: reader.read_window(max(0, end - 40_000), end),
                    )
                    ready_began = perf_counter_ns()
                    raster = _measure("shared_event_raster", stages, lambda: rasterizer(packet))
                    input_uint8 = torch.from_numpy(raster).unsqueeze(0)
                    if args.execution == "graph":
                        frozen = _measure(
                            "frozen_event_graph",
                            stages,
                            lambda: graphs[0](input_uint8),
                            cuda=True,
                        )
                        candidate = _measure(
                            "candidate_event_graph",
                            stages,
                            lambda: graphs[1](input_uint8),
                            cuda=True,
                        )
                    elif args.execution == "direct_shared":
                        shared_tensor = _measure(
                            "shared_event_host_to_device",
                            stages,
                            lambda: (input_uint8.to("cuda").float() / 255).contiguous(
                                memory_format=torch.channels_last
                            ),
                            cuda=True,
                        )
                        frozen = _measure(
                            "frozen_event_direct",
                            stages,
                            lambda: decode(models[0](shared_tensor))[0],
                            cuda=True,
                        )
                        candidate = _measure(
                            "candidate_event_direct",
                            stages,
                            lambda: decode(models[1](shared_tensor))[0],
                            cuda=True,
                        )
                    else:
                        assert dual_graph is not None
                        frozen, candidate = _measure(
                            "dual_event_graph",
                            stages,
                            lambda: dual_graph(input_uint8),
                            cuda=True,
                        )
                    frozen_valid = valid_proposals(frozen)
                    candidate_valid = valid_proposals(candidate)
                    proposals = _measure(
                        "combine_16_plus_16",
                        stages,
                        lambda: combined_rows_vectorized(
                            frozen_valid, candidate_valid
                        )
                        if args.vector_fusion
                        else _proposal_arms([], frozen_valid, candidate_valid)[
                            "combined_event_ceiling"
                        ],
                    )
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
                        "persistent_tracking",
                        stages,
                        lambda: tracker.update(now, observations),
                    )
                    emitted = _measure(
                        "geometry_head",
                        stages,
                        lambda: _emit(
                            update.assignments, histories, now, tracker_head, calibration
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
                    expected = _proposal_arms(
                        [],
                        cached_frozen[sequence][str(now)],
                        cached_candidate[sequence][str(now)],
                    )["combined_event_ceiling"]
                    parity = _proposal_differences(proposals, expected)
                    parity.update(sequence_id=sequence, now_us=now, measured=step >= args.warmup)
                    parity_rows.append(parity)
                    row = {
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
                        emitted_by_sequence[sequence][str(now)] = emitted
                    print(json.dumps(row), flush=True)

    measured_parity = [item for item in parity_rows if item["measured"]]
    local_baseline = (
        json.loads(args.local_baseline.read_text(encoding="utf-8"))
        if args.local_baseline is not None
        else None
    )
    return {
        "schema": "phase_ttc_combined_event_ceiling_latency_v1",
        "status": "measured_exploratory_technical",
        "scientific_role": (
            "exploratory diagnostic ceiling on an exposed development panel; "
            "not a confirmatory candidate or production offer"
        ),
        "gt_in_inference": False,
        "selection_rule": (
            "top16 frozen event proposals plus up to16 candidate proposals, "
            "rejecting only predicted-box IoU >=0.6"
        ),
        "execution": args.execution,
        "vector_fusion": args.vector_fusion,
        "population": {
            "sequence_ids": sequences,
            "warmup_per_sequence": args.warmup,
            "measured_per_sequence": args.frames,
            "measured_ticks": len(rows),
            "references_opened": False,
        },
        "timing_boundary": {
            "inputs_ready_to_emission": "one causal event packet in RAM through JSON TTC",
            "archive_to_emission": "before event HDF5 read through JSON TTC",
            "one_shared_raster": True,
            "percentiles": "direct whole-tick observations; stage percentiles not summed",
        },
        "summary": summarize(rows),
        "proposal_parity": {
            "count_disagreements": sum(
                item["actual_count"] != item["expected_count"] for item in measured_parity
            ),
            "paired": sum(item["paired_rows"] for item in measured_parity),
            "over_one_pixel": sum(item["over_one_pixel"] for item in measured_parity),
            "maximum_corner_discrepancy_pixels": max(
                item["maximum_corner_discrepancy_pixels"] for item in measured_parity
            ),
        },
        "emission_parity": compare_emissions(emitted_by_sequence, frozen_predictions),
        "local_baseline_parity": {
            "path": str(args.local_baseline.resolve()),
            "sha256": sha256(args.local_baseline),
            "exact_json_equal": emitted_by_sequence == local_baseline["emissions"],
            "comparison": compare_emissions(
                emitted_by_sequence, local_baseline["emissions"]
            ),
        }
        if local_baseline is not None
        else None,
        "emissions": emitted_by_sequence,
        "rows": rows,
        "parity_rows": parity_rows,
        "environment": {
            "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda),
            "cpu_threads": torch.get_num_threads(),
        },
        "inputs": {
            "tokens_sha256": sha256(args.tokens),
            "frozen_weights_sha256": sha256(args.frozen_weights),
            "candidate_weights_sha256": sha256(args.candidate_weights),
            "frozen_proposals_sha256": sha256(args.frozen_proposals),
            "candidate_proposals_sha256": sha256(args.candidate_proposals),
            "frozen_predictions_sha256": sha256(args.frozen_predictions),
            "raster_library_sha256": sha256(args.raster_library),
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
        "--frozen-proposals",
        type=Path,
        default=ROOT / "artifacts/sota_20261121/event_detector226/proposals.json",
    )
    result.add_argument(
        "--candidate-proposals",
        type=Path,
        default=ROOT / "artifacts/sota_20261121/event_detector_aug/proposals.json",
    )
    result.add_argument(
        "--frozen-predictions",
        type=Path,
        default=ROOT
        / "artifacts/sota_20261121/event_detector_aug/evaluation/predictions.json",
    )
    result.add_argument(
        "--raster-library",
        type=Path,
        default=Path(r"E:\PHASE_TTC_EVENT226\raster_omp.dll"),
    )
    result.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs/sota_20261121/hybrid_latency/COMBINED_EVENT_MEASUREMENT.json",
    )
    result.add_argument("--sequences", type=int, default=3)
    result.add_argument("--warmup", type=int, default=8)
    result.add_argument("--frames", type=int, default=8)
    result.add_argument(
        "--execution", choices=("graph", "direct_shared", "dual_graph"), default="graph"
    )
    result.add_argument("--vector-fusion", action="store_true")
    result.add_argument("--local-baseline", type=Path)
    return result


def main() -> int:
    args = parser().parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    seal = {
        "schema": "phase_ttc_combined_event_latency_seal_v1",
        "measurement_sha256": sha256(args.output),
        "runner_sha256": sha256(Path(__file__)),
        "references_opened": False,
    }
    args.output.with_suffix(".seal.json").write_text(
        json.dumps(seal, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

