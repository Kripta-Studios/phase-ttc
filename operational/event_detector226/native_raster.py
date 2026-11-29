"""Optional single-pass CPU rasterizer using a caller-supplied compiled library."""

import ctypes
from pathlib import Path

import numpy as np


class NativeRaster:
    """Reuse counters between packets within one stream worker."""

    def __init__(self, library: Path, *, parallel: bool = False) -> None:
        self.lib = ctypes.CDLL(str(library.resolve()))
        self.kernel = self.lib.raster_counts_parallel if parallel else self.lib.raster_counts
        ptr = np.ctypeslib.ndpointer
        self.kernel.argtypes = [
            ptr(dtype=np.int32, ndim=1, flags="C"),
            ptr(dtype=np.int32, ndim=1, flags="C"),
            ptr(dtype=np.int8, ndim=1, flags="C"),
            ctypes.c_size_t,
            ptr(dtype=np.uint8, ndim=1, flags="C"),
            ptr(dtype=np.uint16, ndim=1, flags="C"),
            ptr(dtype=np.uint8, ndim=3, flags="C"),
        ]
        self.kernel.restype = ctypes.c_int
        self.counts = np.empty((4 if parallel else 1) * 2 * 180 * 320, np.uint16)
        self.lut = np.clip(np.log1p(np.arange(1024)) * 40, 0, 255).astype(np.uint8)

    def __call__(self, packet: dict[str, np.ndarray]) -> np.ndarray:
        x, y, p = (packet[key] for key in ("x", "y", "p"))
        if x.shape != y.shape or x.shape != p.shape:
            raise ValueError("mismatched packet arrays")
        out = np.empty((2, 180, 320), np.uint8)
        if self.kernel(x, y, p, len(x), self.lut, self.counts, out):
            raise ValueError("out-of-bounds native event")
        return out
