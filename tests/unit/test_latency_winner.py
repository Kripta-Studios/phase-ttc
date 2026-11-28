from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from operational.latency_winner.measurement import (
    OutputParity,
    arm_summary,
    one_row_per_group,
    scheduled_start_ns,
)
from operational.latency_winner.report import (
    _public_gpu_process,
    _validate_trace,
    _write_public_archive,
)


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


def test_public_archive_opens_every_member_and_contains_no_private_data(
    tmp_path: Path,
) -> None:
    separator = chr(92)
    private_path = "C:" + separator + "Users" + separator + "Secret Name" + separator + "python.exe"
    run = {
        "gpu_processes_before_idle": [f"4321, {private_path}, 9000 MiB"],
        "nested": {"pid": 4321, "label": "medición"},
    }
    records = tmp_path / "records.jsonl"
    records.write_text('{"sample_token":"q"}\n', encoding="utf-8")
    archive = tmp_path / "traces.zip"

    manifest = _write_public_archive(archive, run, records)

    assert manifest["members"] == ["records.jsonl", "run.public.json"]
    with zipfile.ZipFile(archive) as bundle:
        assert sorted(bundle.namelist()) == manifest["members"]
        payloads = {name: bundle.read(name) for name in bundle.namelist()}
        assert all(payloads.values())
    joined = b"\n".join(payloads.values())
    assert private_path.encode() not in joined
    assert b"4321" not in joined
    assert b"Secret Name" not in joined
    assert b"\\u" not in joined
    public_run = json.loads(payloads["run.public.json"].decode("utf-8"))
    assert public_run["gpu_processes_before_idle"] == [
        {"process": "python.exe", "used_memory": "9000 MiB"}
    ]
    assert "pid" not in public_run["nested"]


def test_trace_validation_rejects_tampered_hash_order_and_cross_arm_output(
    tmp_path: Path,
) -> None:
    path = tmp_path / "records.jsonl"
    records = [
        {
            "arm": arm,
            "position": position,
            "row": row,
            "output_sha256": f"output-{position}",
            "producer_ms": 1.0,
            "schedule_lateness_ms": 0.0,
        }
        for arm in ("10hz", "50hz", "consecutive")
        for position, row in enumerate((9, 7))
    ]

    def write(values: list[dict[str, object]]) -> str:
        payload = "".join(json.dumps(value) + "\n" for value in values)
        path.write_text(payload, encoding="utf-8")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    run = {
        "limit": 2,
        "measured_rows": [9, 7],
        "records_sha256": write(records),
        "cross_arm_output_parity_max_abs": 0.0,
        "graph_vs_eager_parity": [{"raw_max_abs": 0.0, "experts_max_abs": 0.0}],
    }
    grouped, expected = _validate_trace(run, path)
    assert expected == 2
    assert all(len(value) == 2 for value in grouped.values())

    path.write_text(path.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        _validate_trace(run, path)

    records[2]["row"] = 8
    run["records_sha256"] = write(records)
    with pytest.raises(ValueError, match="order"):
        _validate_trace(run, path)

    records[2]["row"] = 9
    records[2]["output_sha256"] = "tampered-output"
    run["records_sha256"] = write(records)
    with pytest.raises(ValueError, match="output"):
        _validate_trace(run, path)
