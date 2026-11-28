#!/usr/bin/env python3
"""Run both one-epoch pilots sequentially and always emit a terminal receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def receipt_command(command: list[str]) -> list[str]:
    """Keep executable/flag structure without persisting host-specific paths."""

    return ["<ABSOLUTE_PATH>" if Path(value).is_absolute() else value for value in command]


def run_step(
    name: str, command: list[str], cwd: Path, *, environment: dict[str, str] | None = None
) -> dict[str, Any]:
    started = datetime.now(UTC).isoformat()
    before = time.perf_counter()
    completed = subprocess.run(command, cwd=cwd, check=False, env=environment)
    return {
        "name": name,
        "command": receipt_command(command),
        "returncode": completed.returncode,
        "status": "PASS" if completed.returncode == 0 else "FAIL",
        "started_at": started,
        "ended_at": datetime.now(UTC).isoformat(),
        "wall_seconds": time.perf_counter() - before,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--skip-r-a5", action="store_true")
    parser.add_argument("--skip-garl", action="store_true")
    args = parser.parse_args()
    code_root = args.code_root.resolve(strict=True)
    run_root = args.run_root.resolve()
    if run_root.exists() and any(run_root.iterdir()):
        raise SystemExit(f"run root must be absent or empty: {run_root}")
    run_root.mkdir(parents=True, exist_ok=True)
    receipt_path = run_root / "RUNPOD_BATCH_RECEIPT.json"
    started_at = datetime.now(UTC).isoformat()
    steps: list[dict[str, Any]] = []
    environment = dict(os.environ)
    terminal_status = "FAILED_BEFORE_STEPS"
    error: str | None = None
    returncode = 1
    try:
        preflight = [
            sys.executable,
            "-m",
            "scripts.runpod_pilot.preflight",
            "--bundle-root",
            str(code_root),
            "--require-final-entrypoints",
        ]
        garl_release = environment.get("PHASE_TTC_GARL_RELEASE_ROOT")
        if garl_release:
            preflight.extend(["--garl-release-root", garl_release])
        steps.append(run_step("preflight", preflight, code_root))
        if steps[-1]["returncode"] != 0:
            raise RuntimeError("preflight failed")
        nvme_raw = environment.get("PHASE_TTC_NVME_ROOT")
        if nvme_raw:
            nvme_root = Path(nvme_raw).resolve()
            staging_receipts = run_root / "staging"
            staging_receipts.mkdir(parents=True, exist_ok=True)
            staging_targets = []
            if not args.skip_r_a5:
                staging_targets.append(("r_a5", "PHASE_TTC_DATA_BUNDLE_ROOT"))
            if not args.skip_garl:
                staging_targets.append(("garl_p", "PHASE_TTC_GARL_DATA_ROOT"))
            for name, variable in staging_targets:
                source = environment.get(variable)
                if not source:
                    raise RuntimeError(f"{variable} is required for NVMe staging")
                destination = nvme_root / name
                command = [
                    sys.executable,
                    "-m",
                    "scripts.runpod_pilot.stage_tree",
                    "--source",
                    source,
                    "--destination",
                    str(destination),
                    "--receipt",
                    str(staging_receipts / f"{name.upper()}_NVME_STAGE_RECEIPT.json"),
                ]
                steps.append(run_step(f"stage_{name}", command, code_root, environment=environment))
                if steps[-1]["returncode"] != 0:
                    raise RuntimeError(f"NVMe staging failed for {name}")
                environment[variable] = str(destination)
        planned: list[tuple[str, list[str]]] = []
        if not args.skip_r_a5:
            planned.append(("r_a5", ["bash", "scripts/runpod_pilot/run_r_a5_pilot.sh"]))
        if not args.skip_garl:
            planned.append(("garl_p", ["bash", "scripts/runpod_pilot/run_garl_p_pilot.sh"]))
        for name, command in planned:
            steps.append(run_step(name, command, code_root, environment=environment))
            if steps[-1]["returncode"] != 0:
                raise RuntimeError(f"{name} failed")
        terminal_status = "COMPLETE"
        returncode = 0
    except Exception as caught:  # receipt is the fail-closed boundary
        error = f"{type(caught).__name__}: {caught}"
        terminal_status = "FAILED"
    finally:
        receipt = {
            "schema": "phase_ttc_runpod_pilot_batch_receipt_v1",
            "status": terminal_status,
            "error": error,
            "started_at": started_at,
            "ended_at": datetime.now(UTC).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "code_bundle_index_sha256": file_sha256(code_root / "BUNDLE_INDEX.json"),
            "steps": steps,
            "contains_environment_values": False,
            "operator_next_action": "download run root and verify hashes, then stop compute",
        }
        temporary = receipt_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, receipt_path)
        print(json.dumps(receipt, indent=2, sort_keys=True))
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
