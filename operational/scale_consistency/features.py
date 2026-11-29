"""Deterministic physical-frame jitter and causal track assembly."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from e_jepa_ttc.data.garlttc_eap import normalize_boxes_xyxy
from operational.phase_geometry import geometry
from operational.scale_consistency.inverse import estimate_inverse

WIDTH = 1280.0
HEIGHT = 720.0
JITTER_SIGMA = 0.03


def normalize_history_boxes(value: object) -> NDArray[np.float64]:
    """Normalize the nested Arrow/Pandas box representation to ``[T, 4]``."""

    return np.asarray(normalize_boxes_xyxy(value), dtype=np.float64).reshape(-1, 4)


def _normal(seed: int, key: tuple[str, str, int], axis: str) -> float:
    payload = f"{seed}\0{key[0]}\0{key[1]}\0{key[2]}\0{axis}".encode()
    raw = hashlib.sha256(payload).digest()
    u1 = (int.from_bytes(raw[:8], "big") + 0.5) / 2**64
    u2 = (int.from_bytes(raw[8:16], "big") + 0.5) / 2**64
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def jitter_boxes(
    boxes: NDArray[np.floating], keys: Sequence[tuple[str, str, int]], *, seed: int
) -> NDArray[np.float64]:
    """Apply keyed 3% log-scale jitter, preserving centre and clipping to the sensor."""

    source = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if len(source) != len(keys):
        raise ValueError("jitter keys and boxes differ")
    out = np.empty_like(source)
    for index, (box, key) in enumerate(zip(source, keys, strict=True)):
        cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
        width = (box[2] - box[0] + 1.0) * math.exp(JITTER_SIGMA * _normal(seed, key, "w"))
        height = (box[3] - box[1] + 1.0) * math.exp(JITTER_SIGMA * _normal(seed, key, "h"))
        out[index] = (
            max(0.0, cx - 0.5 * (width - 1.0)),
            max(0.0, cy - 0.5 * (height - 1.0)),
            min(WIDTH - 1.0, cx + 0.5 * (width - 1.0)),
            min(HEIGHT - 1.0, cy + 0.5 * (height - 1.0)),
        )
    return out


def condition_features(frame: pd.DataFrame, *, jitter_seed: int | None) -> dict[str, NDArray]:
    """Compute direct G inputs and inverse diagnostics for aligned dev32 rows."""

    sequences = frame["sequence_id"].astype(str).tolist()
    tracks = frame["track_id"].astype(str).tolist()
    queries = frame["timestamp_us"].to_numpy(np.int64)
    frame_times = [np.asarray(value, dtype=np.int64) for value in frame["frame_timestamps_us"]]
    histories: list[NDArray[np.float64]] = []
    for sequence, track, times, boxes in zip(
        sequences, tracks, frame_times, frame["boxes_xyxy"], strict=True
    ):
        values = normalize_history_boxes(boxes)
        if jitter_seed is not None:
            keys = [(sequence, track, int(time)) for time in times]
            values = jitter_boxes(values, keys, seed=jitter_seed)
        histories.append(values)
    raw, disagreements = geometry.compute_table(
        sequences, tracks, queries, frame_times, histories, window_us=geometry.WINDOW_US
    )
    groups: dict[str, list[int]] = {}
    for index, key in enumerate(zip(sequences, tracks, strict=True)):
        groups.setdefault(f"{key[0]}\0{key[1]}", []).append(index)
    inverse_phi = np.zeros(len(frame), dtype=np.float64)
    inverse_ttc = np.full(len(frame), 60.0, dtype=np.float64)
    gate = np.zeros(len(frame), dtype=np.float64)
    valid = np.zeros(len(frame), dtype=np.bool_)
    frames = np.zeros(len(frame), dtype=np.int16)
    fit_residual = np.full(len(frame), np.inf, dtype=np.float64)
    lag_dispersion = np.full(len(frame), np.inf, dtype=np.float64)
    axis_dispersion = np.full(len(frame), np.inf, dtype=np.float64)
    direction = np.zeros(len(frame), dtype=np.float64)
    for members in groups.values():
        pool = geometry.build_track_pool(
            queries[members], [frame_times[i] for i in members], [histories[i] for i in members]
        )
        for index in members:
            available = pool.available_us <= queries[index]
            estimate = estimate_inverse(
                (pool.frame_us[available] - queries[index]).astype(np.float64) * 1e-6,
                pool.boxes[available],
                query_s=0.0,
            )
            inverse_phi[index] = estimate.phi
            inverse_ttc[index] = estimate.ttc_seconds
            gate[index] = estimate.gate
            valid[index] = estimate.valid
            frames[index] = estimate.frames
            fit_residual[index] = estimate.fit_residual
            lag_dispersion[index] = estimate.lag_dispersion
            axis_dispersion[index] = estimate.axis_dispersion
            direction[index] = estimate.direction_consistency
    return {
        "direct_x": geometry.learned_inputs(raw),
        "geometry_raw": raw,
        "inverse_phi": inverse_phi,
        "inverse_ttc": inverse_ttc,
        "gate": gate,
        "inverse_valid": valid,
        "frames": frames,
        "fit_residual": fit_residual,
        "lag_dispersion": lag_dispersion,
        "axis_dispersion": axis_dispersion,
        "direction_consistency": direction,
        "box_disagreements": np.asarray([disagreements], dtype=np.int64),
    }


__all__ = ["JITTER_SIGMA", "condition_features", "jitter_boxes", "normalize_history_boxes"]

