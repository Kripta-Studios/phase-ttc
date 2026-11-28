"""Causal multi-window motion grouping and prediction sealing for WP7."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeVar, cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, signal

Box = tuple[int, int, int, int]
ReferenceT = TypeVar("ReferenceT")


@dataclass(frozen=True)
class MotionConfig:
    """Frozen parameters of the local-coherence control."""

    grid_size: int = 8
    maximum_regions: int = 32
    history_maps: int = 4
    global_shift_radius_cells: int = 10
    coherence_radius_cells: int = 2
    minimum_support: int = 2
    activity_quantile: float = 0.90
    minimum_activity: float = 0.12
    gaussian_sigma: float = 0.8
    closing_iterations: int = 2
    minimum_component_cells: int = 5
    maximum_component_fraction: float = 0.25

    def __post_init__(self) -> None:
        if self.grid_size < 1 or self.maximum_regions != 32:
            raise ValueError("WP7 control requires a positive grid and exactly 32 regions")
        if self.history_maps < 3 or not 2 <= self.minimum_support < self.history_maps:
            raise ValueError("coherence needs at least three maps and valid temporal support")
        if self.global_shift_radius_cells < 0 or self.coherence_radius_cells < 0:
            raise ValueError("motion radii must be non-negative")
        if not 0 < self.activity_quantile < 1:
            raise ValueError("activity_quantile must be between zero and one")
        if self.closing_iterations < 0 or self.minimum_component_cells < 1:
            raise ValueError("component controls must be non-negative")
        if not 0 < self.maximum_component_fraction <= 1:
            raise ValueError("maximum_component_fraction must be in (0, 1]")


DEFAULT_MOTION_CONFIG = MotionConfig()


def _global_shift(
    previous: NDArray[np.float32], current: NDArray[np.float32], radius: int
) -> tuple[int, int]:
    if radius == 0:
        return 0, 0
    height, width = current.shape
    correlation = signal.fftconvolve(
        current - current.mean(), (previous - previous.mean())[::-1, ::-1], mode="full"
    )
    center_y, center_x = height - 1, width - 1
    radius_y = min(radius, center_y)
    radius_x = min(radius, center_x)
    window = correlation[
        center_y - radius_y : center_y + radius_y + 1,
        center_x - radius_x : center_x + radius_x + 1,
    ]
    offset_y, offset_x = np.unravel_index(int(np.argmax(window)), window.shape)
    return int(offset_y - radius_y), int(offset_x - radius_x)


def _activity(
    previous: NDArray[np.float32], current: NDArray[np.float32], config: MotionConfig
) -> tuple[NDArray[np.bool_], NDArray[np.float32]]:
    shift = _global_shift(previous, current, config.global_shift_radius_cells)
    warped = ndimage.shift(previous, shift, order=0, mode="nearest", prefilter=False)
    residual = ndimage.gaussian_filter(np.maximum(current - warped, 0), config.gaussian_sigma)
    threshold = max(config.minimum_activity, float(np.quantile(residual, config.activity_quantile)))
    return (residual >= threshold) & (current > 0), residual.astype(np.float32, copy=False)


def coherent_motion_proposals(
    activity_maps: Sequence[NDArray[np.floating[Any]]],
    config: MotionConfig = DEFAULT_MOTION_CONFIG,
) -> list[Box]:
    """Group current activity supported by prior causal windows into at most 32 boxes."""
    if len(activity_maps) < config.history_maps:
        maps = activity_maps
    else:
        maps = activity_maps[-config.history_maps :]
    if len(maps) < 3:
        return []
    normalized = [np.asarray(image, dtype=np.float32) for image in maps]
    shape = normalized[0].shape
    if len(shape) != 2 or any(image.shape != shape for image in normalized):
        raise ValueError("activity maps must share one two-dimensional shape")

    pairs = [
        _activity(previous, current, config)
        for previous, current in zip(normalized[:-1], normalized[1:], strict=True)
    ]
    masks = [pair[0] for pair in pairs]
    latest, latest_residual = masks[-1], pairs[-1][1]
    support = latest.astype(np.int16)
    size = 2 * config.coherence_radius_cells + 1
    for prior in masks[:-1]:
        support += ndimage.maximum_filter(prior, size=size, mode="constant").astype(np.int16)
    coherent = latest & (support >= config.minimum_support)
    if config.closing_iterations:
        coherent = ndimage.binary_closing(
            coherent,
            structure=np.ones((3, 3), dtype=bool),
            iterations=config.closing_iterations,
        )
    labels, _ = cast(tuple[NDArray[np.int32], int], ndimage.label(coherent))
    slices = cast(list[tuple[slice, slice] | None], ndimage.find_objects(labels))
    maximum_cells = int(np.ceil(coherent.size * config.maximum_component_fraction))
    candidates: list[tuple[float, int, Box]] = []
    for label, region in enumerate(slices, 1):
        if region is None:
            continue
        component = labels[region] == label
        area = int(component.sum())
        if area < config.minimum_component_cells or area > maximum_cells:
            continue
        y_slice, x_slice = region
        box = (
            x_slice.start * config.grid_size,
            y_slice.start * config.grid_size,
            x_slice.stop * config.grid_size - 1,
            y_slice.stop * config.grid_size - 1,
        )
        score = float(latest_residual[region][component].sum())
        candidates.append((score, area, box))
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [box for _, _, box in candidates[: config.maximum_regions]]


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_sealed_predictions(
    predictions_path: Path,
    seal_path: Path,
    payload: MappingPayload,
    *,
    protocol_sha256: str,
    config: MotionConfig = DEFAULT_MOTION_CONFIG,
) -> dict[str, Any]:
    """Write label-free predictions first, then bind their bytes in a separate seal."""
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    seal = {
        "artifact_type": "phase_ttc_wp7_motion_prediction_seal_v1",
        "predictions_sha256": _digest(predictions_path),
        "protocol_sha256": protocol_sha256,
        "implementation_sha256": _digest(Path(__file__)),
        "motion_config": asdict(config),
        "labels_opened": False,
    }
    seal_path.write_text(json.dumps(seal, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return seal


MappingPayload = dict[str, Any]


def read_sealed_predictions(
    predictions_path: Path,
    seal_path: Path,
    reference_loader: Callable[[], ReferenceT],
    *,
    expected_protocol_sha256: str,
    expected_config: MotionConfig = DEFAULT_MOTION_CONFIG,
) -> tuple[MappingPayload, ReferenceT]:
    """Verify frozen prediction bytes before invoking the reference/label loader."""
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if _digest(predictions_path) != seal.get("predictions_sha256"):
        raise ValueError("prediction seal mismatch")
    if seal.get("protocol_sha256") != expected_protocol_sha256:
        raise ValueError("protocol seal mismatch")
    if seal.get("implementation_sha256") != _digest(Path(__file__)):
        raise ValueError("implementation seal mismatch")
    if seal.get("motion_config") != asdict(expected_config):
        raise ValueError("configuration seal mismatch")
    payload = json.loads(predictions_path.read_text(encoding="utf-8"))
    references = reference_loader()
    return payload, references

