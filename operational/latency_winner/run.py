"""Measure the frozen RGB producers under 10 Hz, 50 Hz and consecutive cadence."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from operational.variant_latency import sampling
from operational.variant_latency.run import (
    PreloadedFrames,
    RGBBranch,
    build_queries,
    environment,
    gpu_telemetry,
    load_work,
    sha256_file,
)

from .measurement import OutputParity, one_row_per_group, scheduled_start_ns

ARMS: tuple[tuple[str, int | None], ...] = (
    ("10hz", 100_000_000),
    ("50hz", 20_000_000),
    ("consecutive", None),
)


def _gpu_processes() -> list[str]:
    command = [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name,used_memory",
        "--format=csv,noheader",
    ]
    try:
        output = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=20
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in output.splitlines() if line.strip()]


def _wait_until(deadline_ns: int | None) -> float:
    if deadline_ns is None:
        return 0.0
    while True:
        remaining_ns = deadline_ns - time.perf_counter_ns()
        if remaining_ns <= 0:
            break
        if remaining_ns > 2_000_000:
            time.sleep((remaining_ns - 1_000_000) / 1e9)
    return max(0.0, (time.perf_counter_ns() - deadline_ns) / 1e6)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--idle-seconds", type=float, default=60.0)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    import psutil
    import torch

    from e_jepa_ttc.rgb_port.data import TarFrameReader

    if args.idle_seconds < 0:
        raise ValueError("idle-seconds must be non-negative")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")

    root = args.root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    began_utc = datetime.now(UTC).isoformat()
    startup = time.perf_counter()
    process = psutil.Process()

    work = load_work(root)
    _, eligible, parquet_receipt = build_queries(root, work, [])
    population = sampling.choose(work["group_id"], eligible)
    measured = list(population.measured[: args.limit] if args.limit else population.measured)
    if args.limit is None and len(measured) != 600:
        raise RuntimeError("the prospective population must contain 600 queries")
    rows = [population.first_call, *population.warmup, *measured]
    queries, _, _ = build_queries(root, work, rows)
    del work

    branch = RGBBranch(root, "cuda")
    prime_seconds = branch.prime()
    reader = TarFrameReader(branch.eap_root, max_open=2, max_frame_cache_bytes=0)
    decoded: dict[int, tuple[Any, Any]] = {}
    png_decode_ms = 0.0
    for row in rows:
        item = queries[row].observations[-1]
        frames: dict[tuple[str, str], np.ndarray[Any, Any]] = {}
        stamp = time.perf_counter_ns()
        for shard, member in zip(
            item["producer_shards"], item["producer_members"], strict=True
        ):
            key = (str(shard), str(member))
            if key not in frames:
                frames[key] = reader.read_uint8(shard, member)
        decoded[row] = branch.decode(item, PreloadedFrames(frames))
        png_decode_ms += (time.perf_counter_ns() - stamp) / 1e6
    reader.close()
    startup_seconds = time.perf_counter() - startup

    parity_rows = one_row_per_group(measured, {row: queries[row].sequence for row in measured})
    eager_parity: list[dict[str, Any]] = []
    with torch.inference_mode():
        for row in parity_rows:
            graph_raw, graph_experts = branch.produce(*decoded[row])
            eager_raw, eager_experts = branch.produce(*decoded[row], eager=True)
            torch.cuda.synchronize()
            raw_abs = float((graph_raw - eager_raw).abs().max())
            expert_abs = float((graph_experts - eager_experts).abs().max())
            if raw_abs > 1e-6 or expert_abs > 1e-6:
                raise RuntimeError("graph/eager parity exceeded 1e-6")
            eager_parity.append(
                {
                    "row": row,
                    "sequence": queries[row].sequence,
                    "raw_max_abs": raw_abs,
                    "experts_max_abs": expert_abs,
                }
            )

    records_path = out / "records.jsonl"
    parity = OutputParity(atol=1e-6)
    peak_rss = process.memory_info().rss
    arm_receipts: list[dict[str, Any]] = []
    with records_path.open("w", encoding="utf-8") as stream:
        for arm_name, period_ns in ARMS:
            telemetry_before_idle = gpu_telemetry()
            processes_before_idle = _gpu_processes()
            if args.idle_seconds:
                time.sleep(args.idle_seconds)
            telemetry_after_idle = gpu_telemetry()
            processes_after_idle = _gpu_processes()

            torch.cuda.synchronize()
            first_started = time.perf_counter_ns()
            first_raw, first_experts = branch.produce(*decoded[population.first_call])
            torch.cuda.synchronize()
            first_ms = (time.perf_counter_ns() - first_started) / 1e6
            if not bool(torch.isfinite(first_raw).all() and torch.isfinite(first_experts).all()):
                raise RuntimeError("non-finite post-idle output")

            warm_anchor = time.perf_counter_ns()
            for index, row in enumerate(population.warmup):
                _wait_until(scheduled_start_ns(warm_anchor, index, period_ns))
                warm_raw, warm_experts = branch.produce(*decoded[row])
                torch.cuda.synchronize()
                if not bool(
                    torch.isfinite(warm_raw).all() and torch.isfinite(warm_experts).all()
                ):
                    raise RuntimeError("non-finite warm-up output")

            anchor = time.perf_counter_ns()
            for index, row in enumerate(measured):
                deadline = scheduled_start_ns(anchor, index, period_ns)
                lateness_ms = _wait_until(deadline)
                started = time.perf_counter_ns()
                raw, experts = branch.produce(*decoded[row])
                torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter_ns() - started) / 1e6
                vector = torch.cat((raw.flatten(), experts.flatten())).detach().cpu().numpy()
                parity.observe(queries[row].token, vector)
                record = {
                    "arm": arm_name,
                    "position": index,
                    "row": row,
                    "sample_token": queries[row].token,
                    "sequence": queries[row].sequence,
                    "producer_ms": elapsed_ms,
                    "schedule_lateness_ms": lateness_ms,
                    "output_sha256": hashlib.sha256(vector.tobytes()).hexdigest(),
                }
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            peak_rss = max(peak_rss, process.memory_info().rss)
            arm_receipts.append(
                {
                    "arm": arm_name,
                    "period_ns": period_ns,
                    "post_idle_first_ms": first_ms,
                    "telemetry_before_idle": telemetry_before_idle,
                    "telemetry_after_idle": telemetry_after_idle,
                    "telemetry_after_arm": gpu_telemetry(),
                    "gpu_processes_before_idle": processes_before_idle,
                    "gpu_processes_after_idle": processes_after_idle,
                    "gpu_processes_after_arm": _gpu_processes(),
                    "system_cpu_percent_after_arm": psutil.cpu_percent(interval=0.1),
                    "system_memory_percent_after_arm": psutil.virtual_memory().percent,
                }
            )

    code_paths = [Path(__file__), Path(__file__).with_name("measurement.py")]
    run = {
        "schema": "latency_winner_producer_cadence_v1",
        "started_utc": began_utc,
        "finished_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": sha256_file(
            root / "docs/sota_20261121/latency_winner/PROTOCOL.md"
        ),
        "population": population.as_json(),
        "measured_rows": measured,
        "limit": args.limit,
        "arms": arm_receipts,
        "idle_seconds": args.idle_seconds,
        "environment": environment("cuda"),
        "host_interference_scope": (
            "Windows WDDM desktop remained active; process inventories and point telemetry "
            "are evidence, not a guarantee of absence between samples"
        ),
        "startup": {
            "seconds_total_excluded": startup_seconds,
            "rgb_bundle_load_seconds": branch.load_seconds,
            "synthetic_shape_priming_seconds": prime_seconds,
            "png_read_crop_normalize_ms_total_excluded": png_decode_ms,
        },
        "peak_rss_bytes": peak_rss,
        "cuda_max_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
        "graph_vs_eager_parity": eager_parity,
        "cross_arm_output_parity_max_abs": parity.max_abs,
        "upstream_sha256": branch.upstream_sha256,
        "inputs": parquet_receipt,
        "records_sha256": sha256_file(records_path),
        "code_sha256": {path.name: sha256_file(path) for path in code_paths},
        "targets_read": False,
        "optimizer_updates": 0,
        "platform_note": platform.platform(),
        "environment_variables_recorded_as_paths": False,
    }
    (out / "run.json").write_text(
        json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "out": str(out),
                "measured_per_arm": len(measured),
                "peak_rss_mib": peak_rss / 2**20,
                "parity_max_abs": parity.max_abs,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
