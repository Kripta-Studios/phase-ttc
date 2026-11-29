"""CPU photometric scale matching and matched causal-history features."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch.nn import functional as torch_functional

from e_jepa_ttc.rgb_port.data import TarFrameReader, as_list, history_observations
from operational.phase_geometry.metrics import MAX_PHASE, MIN_PHASE

SCALES = np.linspace(0.65, 1.45, 17, dtype=np.float64)
HISTORY = 5
WINDOW_US = 600_000
PATCH_SIZE = 20
SEARCH_SIZE = 22


@dataclass(frozen=True)
class ScaleMeasurement:
    """One causal observation represented by photometric and box scale ratios."""

    photo_alpha: float
    box_alpha: float
    dt_s: float
    anchor_us: int
    photo_valid: bool
    geometry_valid: bool
    score: float
    margin: float
    roi_retained: float


def _phase(alpha: float, dt_s: float) -> float:
    """Map previous/current image scale to the released 0.1 s phase."""

    if not math.isfinite(alpha) or not math.isfinite(dt_s) or dt_s <= 0:
        return 0.0
    k = (1.0 - alpha) / dt_s
    return float(np.clip(-np.log1p(np.clip(-0.1 * k, -0.9996645, 0.999999)), MIN_PHASE, MAX_PHASE))


def _gray(frame: NDArray[np.uint8]) -> NDArray[np.float32]:
    return cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / np.float32(255.0)


def _sample(
    gray: NDArray[np.float32], center: tuple[float, float], extent: float, size: int
) -> NDArray[np.float32]:
    if extent <= 1 or size <= 1:
        raise ValueError("positive crop extent and output size required")
    scale = extent / size
    matrix = np.asarray(
        [[scale, 0.0, center[0] - 0.5 * extent], [0.0, scale, center[1] - 0.5 * extent]],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        gray,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def _descriptor(patch: NDArray[np.float32]) -> NDArray[np.float32]:
    luma = patch - float(patch.mean())
    luma /= float(patch.std()) + 1e-4
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    gradient -= float(gradient.mean())
    gradient /= float(gradient.std()) + 1e-4
    return np.stack((luma, gradient), axis=-1)


def _ncc(search: NDArray[np.float32], template: NDArray[np.float32]) -> float:
    values = []
    for channel in range(template.shape[-1]):
        score = cv2.matchTemplate(
            search[..., channel], template[..., channel], cv2.TM_CCOEFF_NORMED
        )
        values.append(float(np.nanmax(score)))
    return 0.65 * values[0] + 0.35 * values[1]


def _retained(box: Sequence[float], shape: tuple[int, ...]) -> float:
    x0, y0, x1, y1 = map(float, box)
    area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    if area <= 0:
        return 0.0
    clipped = max(0.0, min(float(shape[1]), x1) - max(0.0, x0)) * max(
        0.0, min(float(shape[0]), y1) - max(0.0, y0)
    )
    return float(np.clip(clipped / area, 0.0, 1.0))


def measure_observation(observation: Mapping[str, Any], reader: TarFrameReader) -> ScaleMeasurement:
    """Measure expansion from the first/latest real frames of one causal observation."""

    shards = list(map(str, as_list(observation["producer_shards"])))
    members = list(map(str, as_list(observation["producer_members"])))
    times = np.asarray(as_list(observation["producer_sensor_times_us"]), dtype=np.int64)
    available = np.asarray(as_list(observation["producer_available_us"]), dtype=np.int64)
    boxes = np.asarray(as_list(observation["producer_boxes_xyxy"]), dtype=np.float64).reshape(-1, 4)
    anchor = int(observation["anchor_us"])
    if not (len(shards) == len(members) == len(times) == len(available) == len(boxes)):
        raise ValueError("observation RGB arrays are not aligned")
    if len(times) < 2 or np.any(np.diff(times) <= 0) or np.any(available > anchor):
        raise ValueError("observation is not causal and chronological")
    first, current = 0, len(times) - 1
    previous_frame = reader.read_uint8(shards[first], members[first])
    current_frame = reader.read_uint8(shards[current], members[current])
    roi = list(map(float, as_list(observation["roi_xyxy"])))
    retained = min(_retained(roi, previous_frame.shape), _retained(roi, current_frame.shape))
    return measure_crops(
        np.stack((previous_frame, current_frame)),
        boxes[[first, current]],
        times[[first, current]],
        anchor_us=anchor,
        roi_retained=retained,
    )


def measure_crops(
    frames: NDArray[np.uint8],
    boxes: NDArray[np.floating],
    sensor_times_us: NDArray[np.integer],
    *,
    anchor_us: int,
    roi_retained: float,
) -> ScaleMeasurement:
    """Measure one pair already projected into a common physical or cached ROI."""

    pixels = np.asarray(frames, dtype=np.uint8)
    bounds = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    times = np.asarray(sensor_times_us, dtype=np.int64).reshape(-1)
    if pixels.ndim != 4 or pixels.shape[-1] not in {1, 3} or len(pixels) != len(bounds):
        raise ValueError("aligned THWC crops and boxes required")
    if len(times) != len(pixels) or len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("distinct chronological crop times required")
    first, current = 0, len(times) - 1
    dt_s = float((times[current] - times[first]) * 1e-6)
    widths = bounds[:, 2] - bounds[:, 0]
    heights = bounds[:, 3] - bounds[:, 1]
    geometry_valid = bool(
        dt_s > 0 and np.all(widths[[first, current]] > 1) and np.all(heights[[first, current]] > 1)
    )
    box_alpha = (
        float(math.sqrt(widths[first] * heights[first] / (widths[current] * heights[current])))
        if geometry_valid
        else 1.0
    )
    current_extent = 1.25 * max(widths[current], heights[current])
    centers = np.stack(
        ((bounds[:, 0] + bounds[:, 2]) * 0.5, (bounds[:, 1] + bounds[:, 3]) * 0.5),
        axis=1,
    )
    photo_valid = bool(
        geometry_valid
        and roi_retained >= 0.50
        and 12.0 <= current_extent <= 1.5 * max(pixels[current].shape[:2])
    )
    scores = np.full(len(SCALES), -1.0, dtype=np.float64)
    if photo_valid:
        current_patch = _sample(
            _gray(pixels[current]), tuple(centers[current]), current_extent, PATCH_SIZE
        )
        texture = float(current_patch.std())
        photo_valid = texture >= 4.0 / 255.0
        if photo_valid:
            template = _descriptor(current_patch)
            previous_gray = _gray(pixels[first])
            for index, alpha in enumerate(SCALES):
                search = _sample(
                    previous_gray,
                    tuple(centers[first]),
                    current_extent * float(alpha) * (SEARCH_SIZE / PATCH_SIZE),
                    SEARCH_SIZE,
                )
                scores[index] = _ncc(_descriptor(search), template)
    if photo_valid and np.isfinite(scores).all():
        order = np.argsort(scores, kind="stable")[-3:]
        weights = np.exp(12.0 * (scores[order] - scores[order].max()))
        photo_alpha = float(np.sum(SCALES[order] * weights) / np.sum(weights))
        best = float(scores[order[-1]])
        margin = float(best - scores[order[-2]])
    else:
        photo_alpha, best, margin = 1.0, -1.0, 0.0
        photo_valid = False
    return ScaleMeasurement(
        photo_alpha=photo_alpha,
        box_alpha=box_alpha,
        dt_s=dt_s,
        anchor_us=int(anchor_us),
        photo_valid=photo_valid,
        geometry_valid=geometry_valid,
        score=best,
        margin=margin,
        roi_retained=float(roi_retained),
    )


def measure_cached_batch(
    frames: NDArray[np.uint8],
    boxes: NDArray[np.floating],
    sensor_times_us: NDArray[np.integer],
    anchor_us: NDArray[np.integer],
    roi_retained: NDArray[np.floating],
) -> list[ScaleMeasurement]:
    """Vectorized two-thread CPU matcher for one prepared-cache shard."""

    torch.set_num_threads(2)
    pixels = torch.from_numpy(np.asarray(frames, dtype=np.uint8)).float().div_(255.0)
    bounds = torch.from_numpy(np.asarray(boxes, dtype=np.float32))
    times = np.asarray(sensor_times_us, dtype=np.int64)
    anchors = np.asarray(anchor_us, dtype=np.int64)
    retained = np.asarray(roi_retained, dtype=np.float64)
    if pixels.ndim != 5 or pixels.shape[2] != 3 or bounds.shape[:2] != pixels.shape[:2]:
        raise ValueError("batch matcher requires NTCHW RGB and aligned boxes")
    pixels = pixels[:, [0, -1]]
    bounds = bounds[:, [0, -1]]
    times = times[:, [0, -1]]
    batch, _, _, height, width = pixels.shape
    gray = (0.299 * pixels[:, :, 0] + 0.587 * pixels[:, :, 1] + 0.114 * pixels[:, :, 2]).unsqueeze(
        2
    )
    wh = bounds[..., 2:4] - bounds[..., 0:2]
    centers = 0.5 * (bounds[..., 0:2] + bounds[..., 2:4])
    extent = 1.25 * wh[:, -1].amax(dim=1)
    dt = (times[:, -1] - times[:, 0]).astype(np.float64) * 1e-6
    geometry_valid = (
        (dt > 0)
        & (wh[:, 0, 0].numpy() > 1)
        & (wh[:, 0, 1].numpy() > 1)
        & (wh[:, 1, 0].numpy() > 1)
        & (wh[:, 1, 1].numpy() > 1)
    )
    area = wh[..., 0].numpy() * wh[..., 1].numpy()
    box_alpha = np.sqrt(np.maximum(area[:, 0], 1e-9) / np.maximum(area[:, 1], 1e-9))

    def grid(center: torch.Tensor, crop_extent: torch.Tensor, size: int) -> torch.Tensor:
        theta = torch.zeros(len(center), 2, 3, dtype=torch.float32)
        theta[:, 0, 0] = crop_extent / width
        theta[:, 1, 1] = crop_extent / height
        theta[:, 0, 2] = 2.0 * center[:, 0] / width - 1.0
        theta[:, 1, 2] = 2.0 * center[:, 1] / height - 1.0
        return torch_functional.affine_grid(
            theta, (len(center), 1, size, size), align_corners=False
        )

    current = torch_functional.grid_sample(
        gray[:, -1],
        grid(centers[:, -1], extent, PATCH_SIZE),
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )
    scale = torch.from_numpy(SCALES.astype(np.float32))
    previous_center = centers[:, :1, 0:2].expand(-1, len(SCALES), -1).reshape(-1, 2)
    previous_extent = (extent[:, None] * scale[None] * (SEARCH_SIZE / PATCH_SIZE)).reshape(-1)
    previous_input = gray[:, :1].expand(-1, len(SCALES), -1, -1, -1).reshape(-1, 1, height, width)
    search = torch_functional.grid_sample(
        previous_input,
        grid(previous_center, previous_extent, SEARCH_SIZE),
        mode="bilinear",
        padding_mode="reflection",
        align_corners=False,
    )

    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).reshape(
        1, 1, 3, 3
    )
    sobel_y = sobel_x.transpose(-1, -2)

    def describe(value: torch.Tensor) -> torch.Tensor:
        gx = torch_functional.conv2d(value, sobel_x, padding=1)
        gy = torch_functional.conv2d(value, sobel_y, padding=1)
        return torch.cat((value, torch.sqrt(gx.square() + gy.square() + 1e-12)), dim=1)

    template = describe(current).reshape(batch, 2, -1)
    template = (template - template.mean(dim=2, keepdim=True)) / (
        template.std(dim=2, keepdim=True) + 1e-4
    )
    template = template.repeat_interleave(len(SCALES), dim=0).unsqueeze(-1)
    unfolded = torch_functional.unfold(describe(search), kernel_size=PATCH_SIZE)
    unfolded = unfolded.reshape(batch * len(SCALES), 2, PATCH_SIZE**2, -1)
    unfolded = (unfolded - unfolded.mean(dim=2, keepdim=True)) / (
        unfolded.std(dim=2, keepdim=True) + 1e-4
    )
    correlation = (unfolded * template).mean(dim=2)
    scores = (0.65 * correlation[:, 0] + 0.35 * correlation[:, 1]).amax(dim=1)
    scores = scores.reshape(batch, len(SCALES)).numpy()
    texture = current.flatten(1).std(dim=1).numpy()
    valid = (
        geometry_valid
        & (retained >= 0.50)
        & (extent.numpy() >= 12.0)
        & (extent.numpy() <= 1.5 * max(height, width))
        & (texture >= 4.0 / 255.0)
        & np.isfinite(scores).all(axis=1)
    )
    results = []
    for index in range(batch):
        if valid[index]:
            order = np.argsort(scores[index], kind="stable")[-3:]
            weights = np.exp(12.0 * (scores[index, order] - scores[index, order].max()))
            alpha = float(np.sum(SCALES[order] * weights) / np.sum(weights))
            best = float(scores[index, order[-1]])
            margin = float(best - scores[index, order[-2]])
        else:
            alpha, best, margin = 1.0, -1.0, 0.0
        results.append(
            ScaleMeasurement(
                photo_alpha=alpha,
                box_alpha=float(box_alpha[index]) if geometry_valid[index] else 1.0,
                dt_s=float(dt[index]),
                anchor_us=int(anchors[index]),
                photo_valid=bool(valid[index]),
                geometry_valid=bool(geometry_valid[index]),
                score=best,
                margin=margin,
                roi_retained=float(retained[index]),
            )
        )
    return results


def observation_signature(observation: Mapping[str, Any]) -> str:
    if "observation_id" in observation:
        return str(observation["observation_id"])
    members = "\0".join(map(str, as_list(observation["producer_members"])))
    return f"{members}\0{int(observation['anchor_us'])}"


def history_features(
    row: Mapping[str, Any], measurements: Mapping[str, ScaleMeasurement], *, arm: str
) -> NDArray[np.float32]:
    """Build five-slot matched features; no target or future observation is accepted."""

    if arm not in {"PHOTO_MS", "BOX_MS"}:
        raise ValueError("unknown scale-matching arm")
    query_us = int(row["query_time_us"])
    observations = history_observations(row)[-HISTORY:]
    slots = np.zeros((HISTORY, 5), dtype=np.float32)
    phases: list[float] = []
    start = HISTORY - len(observations)
    for slot, observation in enumerate(observations, start=start):
        value = measurements[observation_signature(observation)]
        if value.anchor_us > query_us or query_us - value.anchor_us > WINDOW_US:
            raise ValueError("scale history crossed its causal window")
        valid = value.photo_valid if arm == "PHOTO_MS" else value.geometry_valid
        alpha = value.photo_alpha if arm == "PHOTO_MS" else value.box_alpha
        phase = _phase(alpha, value.dt_s) if valid else 0.0
        slots[slot] = (
            phase,
            value.dt_s,
            (query_us - value.anchor_us) * 1e-6,
            float(valid),
            value.roi_retained,
        )
        if valid:
            phases.append(phase)
    summary = np.asarray(
        [
            np.mean(phases) if phases else 0.0,
            np.std(phases) if phases else 0.0,
            phases[-1] if phases else 0.0,
            len(phases) / HISTORY,
        ],
        dtype=np.float32,
    )
    return np.concatenate((slots.reshape(-1), summary))


__all__ = [
    "HISTORY",
    "SCALES",
    "ScaleMeasurement",
    "history_features",
    "measure_crops",
    "measure_cached_batch",
    "measure_observation",
    "observation_signature",
]
