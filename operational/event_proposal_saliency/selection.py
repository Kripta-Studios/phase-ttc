"""Frozen label-free proposal selection from a causal two-channel event raster."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.ndimage import binary_closing, gaussian_filter, label

from e_jepa_ttc.detection.causal_tracker import box_iou

MAX_PROPOSALS = 32
CARRY_QUOTA = 24
SALIENCY_QUOTA = 8
RASTER_SCALE = 4.0
SMOOTH_SIGMA = 2.0
ACTIVITY_QUANTILE = 0.90
MIN_COMPONENT_PIXELS = 12
CLOSE_SIZE = 5
BOX_EXPANSION = 0.20
MIN_NATIVE_SIDE = 32.0
CROSS_SOURCE_IOU = 0.60
WITHIN_SOURCE_IOU = 0.70
NATIVE_WIDTH = 1280.0
NATIVE_HEIGHT = 720.0


def _valid_box(row: Mapping[str, object]) -> bool:
    box = row.get("box")
    if not isinstance(box, Sequence) or isinstance(box, (str, bytes)) or len(box) != 4:
        return False
    values = np.asarray(box, dtype=np.float64)
    return bool(
        np.isfinite(values).all()
        and values[2] > values[0]
        and values[3] > values[1]
    )


def carry_subset(rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Keep the first 24 nonredundant live-carry emissions without using labels."""
    kept: list[dict[str, object]] = []
    for row in rows:
        if not _valid_box(row):
            continue
        candidate = dict(row)
        if any(
            box_iou(tuple(candidate["box"]), tuple(old["box"])) >= WITHIN_SOURCE_IOU
            for old in kept
        ):
            continue
        kept.append(candidate)
        if len(kept) == CARRY_QUOTA:
            break
    return kept


def _expanded_native_box(
    left: int, top: int, right: int, bottom: int
) -> list[float]:
    width, height = float(right - left), float(bottom - top)
    cx, cy = (left + right) * 0.5, (top + bottom) * 0.5
    width = max(MIN_NATIVE_SIDE / RASTER_SCALE, width * (1.0 + 2.0 * BOX_EXPANSION))
    height = max(MIN_NATIVE_SIDE / RASTER_SCALE, height * (1.0 + 2.0 * BOX_EXPANSION))
    box = np.asarray(
        [cx - width * 0.5, cy - height * 0.5, cx + width * 0.5, cy + height * 0.5]
    ) * RASTER_SCALE
    box[[0, 2]] = np.clip(box[[0, 2]], 0.0, NATIVE_WIDTH)
    box[[1, 3]] = np.clip(box[[1, 3]], 0.0, NATIVE_HEIGHT)
    return box.tolist()


def saliency_rows(raster: np.ndarray) -> list[dict[str, object]]:
    """Generate at most eight boxes from high causal event activity components."""
    if raster.shape != (2, 180, 320):
        raise ValueError(f"expected raster shape (2, 180, 320), got {raster.shape}")
    activity = raster.astype(np.float64).sum(axis=0)
    smooth = gaussian_filter(activity, SMOOTH_SIGMA)
    positive = smooth[smooth > 0]
    if not positive.size:
        return []
    threshold = float(np.quantile(positive, ACTIVITY_QUANTILE))
    mask = binary_closing(smooth >= threshold, structure=np.ones((CLOSE_SIZE, CLOSE_SIZE)))
    components, count = label(mask, structure=np.ones((3, 3)))
    candidates: list[tuple[float, int, dict[str, object]]] = []
    for component_id in range(1, count + 1):
        ys, xs = np.nonzero(components == component_id)
        if len(xs) < MIN_COMPONENT_PIXELS:
            continue
        left, right = int(xs.min()), int(xs.max()) + 1
        top, bottom = int(ys.min()), int(ys.max()) + 1
        mass = float(np.maximum(smooth[ys, xs] - threshold, 0.0).sum())
        compactness = len(xs) / max(1, (right - left) * (bottom - top))
        priority = mass * np.sqrt(float(len(xs))) * max(compactness, 0.05)
        candidates.append(
            (
                -priority,
                component_id,
                {
                    "id": f"saliency_{component_id:04d}",
                    "box": _expanded_native_box(left, top, right, bottom),
                    "source": "causal_event_saliency",
                },
            )
        )
    kept: list[dict[str, object]] = []
    for _, _, candidate in sorted(candidates):
        if any(
            box_iou(tuple(candidate["box"]), tuple(old["box"])) >= WITHIN_SOURCE_IOU
            for old in kept
        ):
            continue
        kept.append(candidate)
        if len(kept) == SALIENCY_QUOTA:
            break
    return kept


def mixed_proposals(
    carry: Sequence[Mapping[str, object]], raster: np.ndarray
) -> list[dict[str, object]]:
    """Return the frozen 24-carry plus up-to-eight saliency proposal arm."""
    selected = carry_subset(carry)
    for candidate in saliency_rows(raster):
        if any(
            box_iou(tuple(candidate["box"]), tuple(old["box"])) >= CROSS_SOURCE_IOU
            for old in selected
        ):
            continue
        selected.append(candidate)
        if len(selected) == MAX_PROPOSALS:
            break
    return selected
