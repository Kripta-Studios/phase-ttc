#!/usr/bin/env python3
"""Verify, stage, and run the standalone R_A5 epoch with durable receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run_logged(
    name: str, command: list[str], root: Path, environment: dict[str, str]
) -> dict[str, Any]:
    stdout_path = root / f"{name}.stdout.log"
    stderr_path = root / f"{name}.stderr.log"
    started_at = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.run(
            command, env=environment, stdout=stdout, stderr=stderr, check=False
        )
    return {
        "name": name,
        "status": "PASS" if process.returncode == 0 else "FAIL",
        "returncode": process.returncode,
        "started_at": started_at,
        "ended_at": datetime.now(UTC).isoformat(),
        "wall_seconds": time.perf_counter() - started,
        "stdout": stdout_path.name,
        "stdout_sha256": sha256(stdout_path),
        "stderr": stderr_path.name,
        "stderr_sha256": sha256(stderr_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", required=True, type=Path)
    parser.add_argument("--source-bundle", required=True, type=Path)
    parser.add_argument("--nvme-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    code = args.code_root.resolve(strict=True)
    source = args.source_bundle.resolve(strict=True)
    nvme = args.nvme_root.resolve()
    run = args.run_root.resolve()
    run.mkdir(parents=True, exist_ok=True)
    receipt_path = run / "R_A5_STANDALONE_RECEIPT.json"
    environment = dict(os.environ)
    environment.update(
        {
            "PYTHONHASHSEED": "7",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "PYTHONPATH": f"{code / 'src'}:{code}",
        }
    )
    steps: list[dict[str, Any]] = []
    status = "FAILED"
    error: str | None = None
    started_at = datetime.now(UTC).isoformat()
    try:
        commands = [
            (
                "VERIFY_GATE",
                [
                    sys.executable,
                    "-m",
                    "operational.outer_comparator_preflight.p_rgb_linux",
                    "verify",
                    "--bundle-root",
                    str(source),
                    "--output",
                    str(run / "P_RGB_VERIFY_RECEIPT.json"),
                ],
            ),
            (
                "STAGE_NVME",
                [
                    sys.executable,
                    "-m",
                    "scripts.runpod_pilot.stage_tree",
                    "--source",
                    str(source),
                    "--destination",
                    str(nvme / "r_a5"),
                    "--receipt",
                    str(run / "R_A5_NVME_STAGE_RECEIPT.json"),
                ],
            ),
            (
                "TRAIN_EPOCH",
                [
                    sys.executable,
                    "-m",
                    "operational.outer_comparator_preflight.p_rgb_linux",
                    "run-r-a5",
                    "--bundle-root",
                    str(nvme / "r_a5"),
                    "--path-map-receipt",
                    str(nvme / "r_a5/PATH_MAP_RECEIPT.json"),
                    "--protocol",
                    str(code / "docs/sota_20261121/matched_outer/PROTOCOL.json"),
                    "--recipe",
                    str(code / "configs/rgb_port/producers.json"),
                    "--authority",
                    str(nvme / "r_a5/metadata/TRAINING_PROTOCOL.json"),
                    "--parity-receipt",
                    str(
                        code
                        / "docs/sota_20261121/outer_comparator_preflight/"
                        "R_A5_HISTORICAL_STEP_PARITY.json"
                    ),
                    "--output-dir",
                    str(run / "epoch"),
                    "--outer-fold",
                    "0",
                    "--inner-validation-fold",
                    "1",
                ],
            ),
        ]
        for name, command in commands:
            step = run_logged(name, command, run, environment)
            steps.append(step)
            if step["returncode"] != 0:
                raise RuntimeError(f"{name} failed")
        status = "COMPLETE"
    except Exception as caught:
        error = f"{type(caught).__name__}: {caught}"
    finally:
        outputs = []
        for path in sorted(item for item in run.rglob("*") if item.is_file()):
            if (
                path == receipt_path
                or path.suffix == ".tmp"
                or path.name.startswith("DRIVER.")
            ):
                continue
            outputs.append(
                {
                    "path": path.relative_to(run).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
        receipt = {
            "schema": "phase_ttc_r_a5_standalone_run_receipt_v1",
            "status": status,
            "error": error,
            "started_at": started_at,
            "ended_at": datetime.now(UTC).isoformat(),
            "steps": steps,
            "outputs": outputs,
            "staging_time_excluded_from_training": True,
            "paths_recorded": False,
        }
        atomic_json(receipt_path, receipt)
        print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0 if status == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
