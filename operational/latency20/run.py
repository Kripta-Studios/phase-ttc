"""Measure RGB-ready to TTC-emission latency for the portable MonoDGP route.

The runner is deliberately label blind: it reads only the public train media
manifest, RGB tar members, calibration, and the predeclared dev token list.
CUDA is synchronized at every stage boundary.  Model construction and warm-up
are outside the service boundary because the measured contract is a persistent
process, while every per-frame CPU/GPU copy remains inside it.
"""

# ruff: noqa: B023 -- callbacks execute synchronously inside their loop iteration.

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import statistics
import sys
import tarfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT)]

from smoke_monodgp_portable import build_detector, sha256  # noqa: E402

from e_jepa_ttc.data.eap import project_box_3d_to_event  # noqa: E402
from e_jepa_ttc.detection.causal_tracker import (  # noqa: E402
    DetectionObservation,
    TrackAssignment,
)
from e_jepa_ttc.detection.development_metrics import CLASSES  # noqa: E402
from e_jepa_ttc.detection.monodgp_eap_adapter import (  # noqa: E402
    camera_yaw_to_ego,
    decode_eap,
    resized_intrinsic,
)
from operational.detector.track_followup.tracker import PersistentCausalTracker  # noqa: E402

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)[:, None, None]
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)[:, None, None]
T = TypeVar("T")


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: list[float], q: float) -> float:
    """Return a deterministic linear percentile."""
    return float(np.percentile(np.asarray(values, dtype=np.float64), q, method="linear"))


class LabelBlindRGB:
    """Read only RGB bytes and calibration for an explicit public-train token list."""

    def __init__(self, root: Path, tokens: list[str]) -> None:
        self.root = root.resolve()
        table = pd.read_parquet(
            self.root / "data/train.parquet",
            columns=[
                "sample_token",
                "sequence_id",
                "split",
                "rgb_shard_path",
                "rgb_member_path",
                "K_event",
                "T_event_ego",
                "rgb_exposure_end_timestamp_us",
            ],
            filters=[("sample_token", "in", tokens)],
        )
        if len(table) != len(tokens) or not table.split.eq("train").all():
            raise ValueError("tokens must resolve uniquely inside public train media")
        self.rows = {str(row["sample_token"]): row for row in table.to_dict("records")}
        self.tokens = tokens
        self.shards: dict[str, tarfile.TarFile] = {}

    def close(self) -> None:
        for shard in self.shards.values():
            shard.close()

    def read(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, str]:
        token = self.tokens[index]
        row = self.rows[token]
        relative = str(row["rgb_shard_path"])
        shard = self.shards.get(relative)
        if shard is None:
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("RGB shard escapes dataset root")
            shard = self.shards[relative] = tarfile.open(path, "r:")
        member = shard.getmember(str(row["rgb_member_path"]))
        stream = shard.extractfile(member)
        if stream is None:
            raise ValueError(f"cannot read {token}")
        with stream:
            encoded = stream.read()
        with Image.open(io.BytesIO(encoded)) as image:
            image.load()
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        intrinsic = np.stack(row["K_event"]).astype(np.float64)
        transform = np.stack(row["T_event_ego"]).astype(np.float64)
        return rgb, intrinsic, transform, int(row["rgb_exposure_end_timestamp_us"]), token


def preprocess(
    rgb: np.ndarray, intrinsic: np.ndarray, width: int, height: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pillow resize plus the exact training normalization, with no label access."""
    original_h, original_w = rgb.shape[:2]
    image = np.asarray(
        Image.fromarray(rgb).resize((width, height), Image.Resampling.BILINEAR)
    )
    tensor = torch.from_numpy(image.copy()).permute(2, 0, 1).float().div_(255.0)
    tensor.sub_(IMAGENET_MEAN).div_(IMAGENET_STD)
    k = resized_intrinsic(intrinsic, (original_w, original_h), (width, height))
    calibration = torch.zeros(3, 4, dtype=torch.float32)
    calibration[:, :3] = torch.from_numpy(k.astype(np.float32))
    size = torch.tensor([width, height], dtype=torch.float32)
    return tensor, calibration, size


def decode_selected(
    outputs: dict[str, torch.Tensor],
    calibration: torch.Tensor,
    transform: np.ndarray,
    size: torch.Tensor,
    *,
    topk: int = 32,
) -> list[dict[str, object]]:
    """Decode only selected queries after one compact device-to-host transfer."""
    # Rank in FP32 even when the backbone is autocast.  This reproduces the
    # frozen decoder's ``detach().float().cpu().sigmoid()`` score semantics.
    logits = outputs["pred_logits"][0].float()
    scores, labels = logits.sigmoid().max(dim=-1)
    count = min(topk, scores.numel())
    selected_scores, selected = torch.topk(scores, count, sorted=True)
    fields = [
        selected_scores[:, None],
        labels[selected, None].float(),
        outputs["pred_boxes"][0, selected].float(),
        outputs["pred_depth"][0, selected].float(),
        outputs["pred_3d_dim"][0, selected].float(),
        outputs["pred_angle"][0, selected].float(),
    ]
    widths = [int(field.shape[1]) for field in fields]
    packed = torch.cat(fields, dim=1).float().cpu().numpy()
    k = calibration[:, :3].numpy().astype(np.float64)
    inverse = np.linalg.inv(transform)
    wh = size.numpy().astype(np.float64)
    predictions: list[dict[str, object]] = []
    for row in packed:
        cursor = 0
        chunks = []
        for width in widths:
            chunks.append(row[cursor : cursor + width])
            cursor += width
        score, label = float(chunks[0][0]), int(chunks[1][0])
        box, depth, hwl, angle = chunks[2], float(chunks[3][0]), chunks[4], chunks[5]
        if depth <= 0 or np.any(hwl <= 0):
            continue
        uv = box[:2] * wh
        ray = np.linalg.solve(k, np.asarray([uv[0], uv[1], 1.0]))
        camera_center = ray * (depth / ray[2])
        ego_center = inverse[:3, :3] @ camera_center + inverse[:3, 3]
        heading_bin = int(np.argmax(angle[:12]))
        alpha = heading_bin * 2 * math.pi / 12 + float(angle[12 + heading_bin])
        camera_yaw = alpha + math.atan2(camera_center[0], camera_center[2])
        predictions.append(
            {
                "class_name": CLASSES[label],
                "translation_m": ego_center.tolist(),
                "size_lwh_m": hwl[[2, 1, 0]].astype(float).tolist(),
                "yaw_rad": camera_yaw_to_ego(camera_yaw, transform[:3, :3]),
                "score": score,
            }
        )
    return predictions


def project(
    predictions: list[dict[str, object]], k: np.ndarray, transform: np.ndarray
) -> list[DetectionObservation]:
    """Project decoded cuboids to event boxes for the causal tracker."""
    observations = []
    for index, prediction in enumerate(predictions):
        box = [
            *map(float, prediction["translation_m"]),
            *map(float, prediction["size_lwh_m"]),
            float(prediction["yaw_rad"]),
        ]
        try:
            _, square, _, _ = project_box_3d_to_event(box, k, transform)
        except ValueError:
            continue
        observations.append(
            DetectionObservation(
                detection_id=str(index),
                class_name=str(prediction["class_name"]),
                score=float(prediction["score"]),
                event_square=square,
            )
        )
    return observations


def geometry_ttc(
    histories: dict[str, list[tuple[int, tuple[float, float, float, float]]]],
    assignments: Sequence[TrackAssignment],
    now: int,
) -> list[dict[str, object]]:
    """Emit causal TTC from two measured box areas; invalid expansion emits null."""
    emitted = []
    for assignment in assignments:
        track_id = assignment.track.object_id
        box = assignment.detection.event_square
        history = histories[track_id]
        history.append((now, box))
        del history[:-2]
        ttc = None
        if len(history) == 2:
            (t0, a), (t1, b) = history
            area0 = max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)
            area1 = max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
            scale = math.sqrt(area1 / area0)
            if scale > 1.0 and t1 > t0:
                ttc = (t1 - t0) / 1e6 / (scale - 1.0)
        emitted.append({"track_id": track_id, "ttc_seconds": ttc})
    return emitted


def measured(
    stages: dict[str, float], name: str, function: Callable[[], T], *, cuda: bool = False
) -> T:
    """Run a synchronous stage and preserve synchronization overhead."""
    if cuda:
        torch.cuda.synchronize()
    began = time.perf_counter_ns()
    value = function()
    if cuda:
        torch.cuda.synchronize()
    stages[name] = (time.perf_counter_ns() - began) / 1e6
    return value


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stages = sorted(rows[0]["stages_ms"])
    return {
        "frames": len(rows),
        "stages_ms": {
            stage: {
                "median": statistics.median(row["stages_ms"][stage] for row in rows),
                "p95": percentile([row["stages_ms"][stage] for row in rows], 95),
                "max": max(row["stages_ms"][stage] for row in rows),
            }
            for stage in stages
        },
        "end_to_end_ms": {
            "median": statistics.median(row["end_to_end_ms"] for row in rows),
            "p95": percentile([row["end_to_end_ms"] for row in rows], 95),
            "max": max(row["end_to_end_ms"] for row in rows),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--profile", choices=("fp32", "tf32", "bf16"), default="fp32")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    manifest = json.loads(args.tokens.read_text(encoding="utf-8"))
    all_tokens = list(map(str, manifest["sample_tokens"]))
    # One contiguous clip is required for a meaningful tracker path.
    first_sequence = all_tokens[0].split(":", 1)[0]
    tokens = [token for token in all_tokens if token.startswith(first_sequence + ":")][
        : args.warmup + args.frames
    ]
    if len(tokens) < args.warmup + args.frames:
        raise ValueError("token manifest lacks enough contiguous frames")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high" if args.profile == "tf32" else "highest")
    torch.backends.cuda.matmul.allow_tf32 = args.profile == "tf32"
    torch.backends.cudnn.allow_tf32 = args.profile == "tf32"
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    group_num = int(payload.get("config", {}).get("group_num", 11))
    has_velocity = any(str(key).startswith("velocity_embed.") for key in payload["model"])
    model, _, config = build_detector(
        args.source_root, group_num=group_num, predict_velocity=has_velocity
    )
    model.load_state_dict(payload["model"], strict=True)
    model.eval().requires_grad_(False)
    del payload
    amp = args.profile == "bf16"
    reader = LabelBlindRGB(args.data_root, tokens)
    rows: list[dict[str, Any]] = []
    tracker = PersistentCausalTracker(confirm_hits=1)
    histories: dict[str, list[tuple[int, tuple[float, float, float, float]]]] = defaultdict(list)
    parity: list[dict[str, Any]] = []
    try:
        with torch.inference_mode():
            for index in range(len(tokens)):
                stages: dict[str, float] = {}

                rgb, k_native, transform, now, token = measured(
                    stages, "rgb_decode", lambda: reader.read(index)
                )
                image, calibration, size = measured(
                    stages,
                    "preprocess",
                    lambda: preprocess(rgb, k_native, args.width, args.height),
                )
                gpu_inputs = measured(
                    stages,
                    "host_to_device",
                    lambda: (
                        image.unsqueeze(0).cuda(),
                        calibration.unsqueeze(0).cuda(),
                        size.unsqueeze(0).cuda(),
                    ),
                    cuda=True,
                )
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    outputs = measured(
                        stages,
                        "detector",
                        lambda gpu_inputs=gpu_inputs: model(
                            gpu_inputs[0], gpu_inputs[1], None, gpu_inputs[2]
                        ),
                        cuda=True,
                    )
                predictions = measured(
                    stages,
                    "decode_postprocess",
                    lambda outputs=outputs: decode_selected(
                        outputs, calibration, transform, size
                    ),
                    cuda=True,
                )
                observations = measured(
                    stages, "project", lambda: project(predictions, k_native, transform)
                )
                update = measured(
                    stages, "tracker", lambda: tracker.update(now, observations)
                )
                emission = measured(
                    stages,
                    "ttc_and_emission",
                    lambda: geometry_ttc(histories, update.assignments, now),
                )
                measured(
                    stages,
                    "_serialization_inner", lambda: json.dumps(emission, allow_nan=False)
                )
                stages["serialization"] = stages.pop("_serialization_inner")
                total = sum(stages.values())
                row = {
                    "token": token,
                    "warmup": index < args.warmup,
                    "detections": len(predictions),
                    "tracked": len(update.assignments),
                    "ttc_emitted": sum(item["ttc_seconds"] is not None for item in emission),
                    "stages_ms": stages,
                    "end_to_end_ms": total,
                }
                if index == args.warmup:
                    legacy_outputs = {
                        key: value.float() if isinstance(value, torch.Tensor) else value
                        for key, value in outputs.items()
                    }
                    legacy, _ = decode_eap(
                        legacy_outputs, 0, calibration, transform, size, topk=32
                    )
                    parity.append(
                        {
                            "token": token,
                            "legacy_count": len(legacy),
                            "optimized_count": len(predictions),
                            "exact_json_equal": legacy == predictions,
                            "max_score_abs_difference": max(
                                [
                                    abs(float(a["score"]) - float(b["score"]))
                                    for a, b in zip(legacy, predictions, strict=False)
                                ]
                                or [0.0]
                            ),
                        }
                    )
                if index >= args.warmup:
                    rows.append(row)
                print(json.dumps(row), flush=True)
                del outputs, gpu_inputs
    finally:
        reader.close()
    report = {
        "status": "measured",
        "scope": "public_train_dev_clip_rgb_bytes_ready_to_serialized_geometry_ttc",
        "excluded_from_boundary": ["sensor exposure", "tar storage I/O", "process/model startup"],
        "included_in_boundary": [
            "tar member decode",
            "resize_normalize",
            "host_to_device_and_sync",
            "MonoDGP_forward_and_sync",
            "device_to_host_decode",
            "3D_to_event_projection",
            "persistent_tracking",
            "causal_geometry_ttc",
            "JSON_serialization",
        ],
        "profile": args.profile,
        "persistent_process": True,
        "batch_size": 1,
        "image_hw": [args.height, args.width],
        "warmup_frames": args.warmup,
        "measured_frames": args.frames,
        "sequence_id": first_sequence,
        "summary": summary(rows),
        "rows": rows,
        "decoder_parity": parity,
        "goal_p95_ms": 20.0,
        "goal_met": summary(rows)["end_to_end_ms"]["p95"] < 20.0,
        "environment": {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "cpu_threads": torch.get_num_threads(),
        },
        "inputs": {
            "checkpoint": str(args.checkpoint.resolve()),
            "checkpoint_sha256": _digest(args.checkpoint),
            "source_root": str(args.source_root.resolve()),
            "tokens_sha256": _digest(args.tokens),
            "runner_sha256": sha256(Path(__file__)),
            "model_config": config,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
