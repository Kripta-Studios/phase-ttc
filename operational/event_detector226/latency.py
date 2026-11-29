"""Time the event-native detector, persistent tracker, and calibrated TTC per frame."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from e_jepa_ttc.data.eap import EAPEventReader
from e_jepa_ttc.detection.causal_tracker import DetectionObservation, TrackAssignment
from e_jepa_ttc.simplex_t.phase import phase_to_ttc
from operational.detector.track_followup.run import TRACKER_CONFIG
from operational.detector.track_followup.tracker import PersistentCausalTracker
from operational.event_detector226.batch_geometry import batch_geometry
from operational.event_detector226.cuda_graph import GraphDetector
from operational.event_detector226.data import raster
from operational.event_detector226.fast_tracker import ScalarCostTracker
from operational.event_detector226.native_raster import NativeRaster
from operational.event_detector226.train import CenterDetector, decode
from operational.phase_geometry import geometry
from operational.variant_latency.run import HeadRunner

ROOT = Path(__file__).resolve().parents[2]


def emission(
    assignments: tuple[TrackAssignment, ...],
    histories: dict,
    now: int,
    head: HeadRunner,
    calibration: dict,
    point_only: bool = False,
) -> bytes:
    rows, ids, result = [], [], []
    for assignment in assignments:
        track = assignment.track.object_id
        box = assignment.detection.event_square
        history = histories.setdefault(track, [])
        history.append((now, box))
        history[:] = [pair for pair in history if pair[0] >= now - geometry.WINDOW_US]
        result.append(dict(track=track, box=box, ttc=None))
        if assignment.phase_admissible:
            rows.append(history)
            ids.append(len(result) - 1)
    if rows:
        values, anchors = batch_geometry(rows, now)
        inp, anchor = torch.from_numpy(values), torch.from_numpy(anchors)
        if point_only:
            correction = head.model.output(head.model.mlp(inp))[:, 0]
            raw = phase_to_ttc(anchor + 0.03 * correction).numpy()
        else:
            raw = head.model(inp, anchor, torch.zeros(len(ids), 2))["ttc"].numpy()
        calibrated = np.interp(raw, calibration["x_thresholds"], calibration["y_thresholds"])
        for idx, value in zip(ids, calibrated, strict=True):
            result[idx]["ttc"] = float(value)
    return json.dumps(result, allow_nan=False).encode()


def measure(
    cache: Path,
    eap: Path,
    weights: Path,
    output: Path,
    device: str,
    scalar_cost: bool,
    raster_library: Path | None,
    parallel_raster: bool,
    verify_cache: bool,
    graph: bool,
    vector_cost: bool,
    point_only: bool,
    emissions: Path | None,
) -> None:
    rasterize = NativeRaster(raster_library, parallel=parallel_raster) if raster_library else raster
    torch.set_num_threads(1)
    model = CenterDetector().eval().to(device, memory_format=torch.channels_last)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location=device))
    head = HeadRunner("GEO_LEARNED", ROOT, "cpu")
    calibration = json.loads(
        (ROOT / "docs/sota_20261121/detector_calibration/run/MODELS.json").read_text()
    )["models"]["GEO_LEARNED"]
    rows = []
    recorded: dict[str, dict[str, list]] = {}
    verified = 0
    cache_hashes = {}
    calibration_path = ROOT / "docs/sota_20261121/detector_calibration/run/MODELS.json"
    with torch.inference_mode():
        detector_graph = GraphDetector(model) if graph and device == "cuda" else None
        if graph and detector_graph is None:
            raise ValueError("graph mode requires CUDA")
        for path in sorted((cache / "panel").glob("*.npz")):
            cache_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            if vector_cost:
                from operational.event_detector226.vector_tracker import VectorCostTracker

                tracker = VectorCostTracker(**TRACKER_CONFIG)
            else:
                tracker = (ScalarCostTracker if scalar_cost else PersistentCausalTracker)(
                    **TRACKER_CONFIG
                )
            histories = {}
            with (
                EAPEventReader(eap / "data/train" / path.stem / "events.h5") as reader,
                np.load(path) as archive,
            ):
                cached = archive["images"] if verify_cache else None
                for pos, (stamp, end) in enumerate(
                    zip(archive["times"], archive["ends"], strict=True)
                ):
                    now = int(stamp)
                    end = int(end) // 1000 * 1000
                    start = perf_counter_ns()
                    packet = reader.read_window(max(0, end - 40000), end)
                    received = perf_counter_ns()
                    image = rasterize(packet)
                    rasterized = perf_counter_ns()
                    input_uint8 = torch.from_numpy(image).unsqueeze(0)
                    if detector_graph is not None:
                        peaks = detector_graph(input_uint8)
                    else:
                        tensor = input_uint8.to(device).float() / 255
                        peaks = decode(model(tensor.contiguous(memory_format=torch.channels_last)))[
                            0
                        ]
                    detected = perf_counter_ns()
                    observations = [
                        DetectionObservation(
                            detection_id=str(i),
                            class_name="object",
                            score=b[4],
                            event_square=tuple(b[:4]),
                        )
                        for i, b in enumerate(peaks)
                        if b[2] > b[0] and b[3] > b[1] and b[4] >= 0
                    ]
                    update = tracker.update(now, observations)
                    tracked = perf_counter_ns()
                    payload = emission(
                        update.assignments, histories, now, head, calibration, point_only
                    )
                    done = perf_counter_ns()
                    if cached is not None:
                        if not np.array_equal(image, cached[pos]):
                            raise ValueError(f"raster mismatch {path.stem} at {now}")
                        verified += 1
                    if pos >= 8:
                        if emissions is not None:
                            recorded.setdefault(path.stem, {})[str(now)] = json.loads(payload)
                        rows.append(
                            dict(
                                seq=path.stem,
                                now=now,
                                events=len(packet["x"]),
                                bytes=len(payload),
                                disk_ms=(received - start) / 1e6,
                                raster_ms=(rasterized - received) / 1e6,
                                network_transfer_and_decode_ms=(detected - rasterized) / 1e6,
                                tracking_ms=(tracked - detected) / 1e6,
                                head_output_ms=(done - tracked) / 1e6,
                                event_packet_to_output_ms=(done - received) / 1e6,
                                archive_to_output_ms=(done - start) / 1e6,
                            )
                        )
    metrics = {
        k: dict(
            p50=float(np.percentile([r[k] for r in rows], 50)),
            p95=float(np.percentile([r[k] for r in rows], 95)),
        )
        for k in rows[0]
        if k.endswith("_ms")
    }
    emission_hash = None
    if emissions is not None:
        emissions.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(recorded, allow_nan=False, separators=(",", ":")).encode()
        with emissions.open("xb") as stream:
            stream.write(encoded)
        emission_hash = hashlib.sha256(encoded).hexdigest()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            dict(
                device=device,
                n=len(rows),
                batch_size=1,
                scalar_cost=scalar_cost,
                native_raster=bool(raster_library),
                graph=graph,
                vector_cost=vector_cost,
                point_only=point_only,
                parallel_raster=parallel_raster,
                weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                torch_version=str(torch.__version__),
                gpu=torch.cuda.get_device_name() if device == "cuda" else None,
                verified_cache_packets=verified,
                emissions_sha256=emission_hash,
                cache_hashes=cache_hashes,
                geo_sha256=head.sha256,
                calibration_sha256=hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
                sources={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [
                        Path(__file__),
                        Path(__file__).with_name("batch_geometry.py"),
                        Path(__file__).with_name("fast_tracker.py"),
                        Path(__file__).with_name("native_raster.py"),
                        Path(__file__).with_name("raster.c"),
                        Path(__file__).with_name("cuda_graph.py"),
                        Path(__file__).with_name("vector_tracker.py"),
                    ]
                },
                library_sha256=hashlib.sha256(raster_library.read_bytes()).hexdigest()
                if raster_library
                else None,
                platform=platform.platform(),
                processor=platform.processor(),
                warmup_per_clip=8,
                event_window_us=40000,
                metrics=metrics,
                rows=rows,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["cache", "eap", "weights", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--scalar-cost", action="store_true")
    p.add_argument("--raster-library", type=Path)
    p.add_argument("--parallel-raster", action="store_true")
    p.add_argument("--verify-cache", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--vector-cost", action="store_true")
    p.add_argument("--point-only", action="store_true")
    p.add_argument("--emissions", type=Path)
    args = p.parse_args()
    measure(**vars(args))
