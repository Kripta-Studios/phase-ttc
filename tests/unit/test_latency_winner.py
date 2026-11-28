from __future__ import annotations

import numpy as np
import pytest

from operational.latency_winner.measurement import (
    OutputParity,
    arm_summary,
    one_row_per_group,
    scheduled_start_ns,
)
from operational.latency_winner.report import _public_gpu_process


def test_scheduled_start_uses_absolute_period_without_drift() -> None:
    anchor = 1_000_000_000
    assert scheduled_start_ns(anchor, 0, 20_000_000) == anchor
    assert scheduled_start_ns(anchor, 37, 20_000_000) == anchor + 740_000_000
    assert scheduled_start_ns(anchor, 37, None) is None


def test_arm_summary_uses_linear_quantiles_and_strict_deadline() -> None:
    summary = arm_summary([1.0, 2.0, 3.0, 20.0], [0.0, 0.1, 0.2, 0.3])
    assert summary["n"] == 4
    assert summary["median_ms"] == 2.5
    assert summary["p95_ms"] == pytest.approx(17.45)
    assert summary["ge_20ms"] == 1
    assert summary["strictly_under_20ms"] == 3
    assert summary["max_schedule_lateness_ms"] == 0.3


def test_output_parity_fails_closed_on_nonfinite_or_drift() -> None:
    reference = np.asarray([1.0, 2.0], dtype=np.float32)
    parity = OutputParity(atol=1e-6)
    parity.observe("q", reference)
    parity.observe("q", reference + np.float32(5e-7))
    assert parity.max_abs <= 1e-6
    with pytest.raises(ValueError, match="parity"):
        parity.observe("q", reference + np.float32(2e-6))
    with pytest.raises(ValueError, match="non-finite"):
        OutputParity().observe("bad", np.asarray([np.nan], dtype=np.float32))


def test_one_row_per_group_accepts_bounded_smoke_population() -> None:
    assert one_row_per_group([8, 4], {8: "B", 4: "A"}) == [8, 4]
    assert one_row_per_group([8, 4, 3], {8: "B", 4: "A", 3: "B"}) == [8, 4]


def test_public_gpu_process_strips_host_paths_and_usernames() -> None:
    value = _public_gpu_process(
        r"123, private-folder\python.exe, 9123 MiB"
    )
    assert value == {"process": "python.exe", "used_memory": "9123 MiB"}
    assert "private-folder" not in str(value)
