"""Batch the geometry head's causal features for all measured tracks at a tick."""

import numpy as np

from operational.phase_geometry import geometry as geo


def batch_geometry(histories: list[list[tuple]], now: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute the ten head features and phase anchor from validated tracker histories."""
    count = np.array([len(h) for h in histories])
    if len(count) == 0 or count.min() < 1:
        raise ValueError("expected nonempty measured histories")
    cols = int(count.max())
    b = np.ones((len(count), cols, 4), np.float64)
    x = np.zeros((len(count), cols))
    for i, hist in enumerate(histories):
        stamps, boxes = zip(*hist, strict=True)
        x[i, : len(hist)] = (np.asarray(stamps, dtype=np.int64) - now) * 1e-6
        b[i, : len(hist)] = boxes
    mask = np.arange(cols)[None, :] < count[:, None]
    w = b[:, :, 2] - b[:, :, 0] + 1
    h = b[:, :, 3] - b[:, :, 1] + 1
    logs = np.stack([0.5 * (np.log(w) + np.log(h)), np.log(h), np.log(w)], axis=2)
    xc = (x - x.sum(1)[:, None] / count[:, None]) * mask
    mean = (logs * mask[:, :, None]).sum(1) / count[:, None]
    centered = (logs - mean[:, None, :]) * mask[:, :, None]
    denom = (xc * xc).sum(1)
    slopes = (xc[:, :, None] * centered).sum(1) / np.where(denom > 0, denom, 1)[:, None]
    err = centered[:, :, 0] - slopes[:, 0, None] * xc
    rms = np.where(count >= 3, np.sqrt((err * err).sum(1) / count), 0)
    row = np.arange(len(count))
    idx = count - 1
    prev = np.maximum(idx - 1, 0)
    dt = x[row, idx] - x[row, prev]
    last = (logs[row, idx, 0] - logs[row, prev, 0]) / np.where(dt > 0, dt, 1)
    phase = np.clip(
        geo.slope_to_phase(np.column_stack([slopes, last])),
        -geo.LEARNED_PHASE_CLIP,
        geo.LEARNED_PHASE_CLIP,
    )
    tx, ty = geo.truncation_flags(b[row, idx])
    inputs = np.column_stack(
        [
            phase / geo.PHASE_SCALE,
            count / geo.MAX_FRAMES_NORMALIZER,
            (x[row, idx] - x[:, 0]) / (geo.WINDOW_US * 1e-6),
            tx,
            ty,
            100 * rms,
            np.log(np.sqrt(w[row, idx] * h[row, idx]) / geo.IMAGE_HEIGHT),
        ]
    )
    return inputs.astype(np.float32), phase[:, 0].astype(np.float32)
