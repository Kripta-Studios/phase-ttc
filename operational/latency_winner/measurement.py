"""Pure measurement contracts used by the WP5 GPU runner and report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


def scheduled_start_ns(anchor_ns: int, index: int, period_ns: int | None) -> int | None:
    """Return an absolute start deadline, or ``None`` for consecutive execution."""
    if index < 0:
        raise ValueError("index must be non-negative")
    if period_ns is None:
        return None
    if period_ns <= 0:
        raise ValueError("period must be positive")
    return int(anchor_ns) + int(index) * int(period_ns)


def one_row_per_group(rows: list[int], groups: dict[int, str]) -> list[int]:
    """Select the first row of every group present in a possibly bounded population."""
    selected: list[int] = []
    seen: set[str] = set()
    for row in rows:
        group = groups[row]
        if group not in seen:
            selected.append(row)
            seen.add(group)
    return selected


def arm_summary(latency_ms: list[float], lateness_ms: list[float]) -> dict[str, Any]:
    """Linear latency quantiles and strict 20 ms counts, without outlier removal."""
    values = np.asarray(latency_ms, dtype=np.float64)
    late = np.asarray(lateness_ms, dtype=np.float64)
    if values.ndim != 1 or not len(values) or values.shape != late.shape:
        raise ValueError("latency and lateness must be aligned non-empty vectors")
    if not bool(np.isfinite(values).all()) or not bool(np.isfinite(late).all()):
        raise ValueError("latency and lateness must be finite")
    return {
        "n": int(len(values)),
        "mean_ms": float(np.mean(values)),
        "median_ms": float(np.percentile(values, 50, method="linear")),
        "p95_ms": float(np.percentile(values, 95, method="linear")),
        "p99_ms": float(np.percentile(values, 99, method="linear")),
        "max_ms": float(np.max(values)),
        "ge_20ms": int(np.count_nonzero(values >= 20.0)),
        "strictly_under_20ms": int(np.count_nonzero(values < 20.0)),
        "median_schedule_lateness_ms": float(np.percentile(late, 50, method="linear")),
        "p95_schedule_lateness_ms": float(np.percentile(late, 95, method="linear")),
        "max_schedule_lateness_ms": float(np.max(late)),
        "early_half_median_ms": float(np.median(values[: len(values) // 2])),
        "late_half_median_ms": float(np.median(values[len(values) // 2 :])),
    }


@dataclass
class OutputParity:
    """Fail-closed per-query output parity across repeated measurement arms."""

    atol: float = 1e-6
    references: dict[str, NDArray[np.float32]] = field(default_factory=dict)
    max_abs: float = 0.0

    def observe(self, key: str, value: NDArray[Any]) -> None:
        """Store the first value for ``key`` and compare every later observation."""
        current = np.asarray(value, dtype=np.float32)
        if not bool(np.isfinite(current).all()):
            raise ValueError(f"non-finite output for {key}")
        reference = self.references.get(key)
        if reference is None:
            self.references[key] = current.copy()
            return
        if reference.shape != current.shape:
            raise ValueError(f"parity shape changed for {key}")
        difference = float(np.max(np.abs(reference - current), initial=0.0))
        self.max_abs = max(self.max_abs, difference)
        if difference > self.atol:
            raise ValueError(f"parity drift for {key}: {difference} > {self.atol}")


__all__ = ["OutputParity", "arm_summary", "one_row_per_group", "scheduled_start_ns"]
