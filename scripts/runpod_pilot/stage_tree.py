#!/usr/bin/env python3
"""Copy one immutable data tree to caller-selected local NVMe with SHA verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

INTERNAL_RECEIPT = ".PHASE_TTC_STAGE_RECEIPT.json"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def copy_and_digest(source: Path, destination: Path) -> str:
    value = hashlib.sha256()
    with source.open("rb") as reader, destination.open("xb") as writer:
        for chunk in iter(lambda: reader.read(8 * 1024 * 1024), b""):
            value.update(chunk)
            writer.write(chunk)
    return value.hexdigest()


def inventory(root: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        if path.name == INTERNAL_RECEIPT:
            continue
        rows.append(
            {
                "relative_path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
        )
    return rows


def inventory_hash(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    args = parser.parse_args()
    source = args.source.resolve(strict=True)
    destination = (
        args.destination.resolve() if args.destination.exists() else args.destination.absolute()
    )
    started_at = datetime.now(UTC).isoformat()
    started = time.perf_counter()
    receipt: dict[str, Any] = {
        "schema": "phase_ttc_verified_nvme_stage_v1",
        "status": "FAILED",
        "started_at": started_at,
        "source_path_recorded": False,
        "destination_path_recorded": False,
    }
    returncode = 1
    try:
        internal = destination / INTERNAL_RECEIPT
        reused = False
        if destination.exists():
            source_rows = inventory(source)
            source_hash = inventory_hash(source_rows)
            if not internal.is_file():
                raise RuntimeError("destination exists without a PHASE-TTC staging receipt")
            previous = json.loads(internal.read_text(encoding="utf-8"))
            if previous.get("tree_manifest_sha256") != source_hash:
                raise RuntimeError("existing destination belongs to a different source tree")
            destination_rows = inventory(destination)
            if destination_rows != source_rows:
                raise RuntimeError("existing staged tree differs despite its receipt")
            reused = True
        else:
            destination.mkdir(parents=True)
            source_rows = []
            source_files = sorted(item for item in source.rglob("*") if item.is_file())
            for source_file in source_files:
                relative = source_file.relative_to(source).as_posix()
                destination_file = destination / relative
                destination_file.parent.mkdir(parents=True, exist_ok=True)
                source_rows.append(
                    {
                        "relative_path": relative,
                        "bytes": source_file.stat().st_size,
                        "sha256": copy_and_digest(source_file, destination_file),
                    }
                )
            source_hash = inventory_hash(source_rows)
            destination_rows = inventory(destination)
            if destination_rows != source_rows:
                raise RuntimeError("staged tree differs after copy")
        terminal = {
            "schema": "phase_ttc_verified_nvme_stage_internal_v1",
            "status": "COMPLETE",
            "tree_manifest_sha256": source_hash,
            "files": len(source_rows),
            "bytes": sum(int(row["bytes"]) for row in source_rows),
        }
        atomic_json(internal, terminal)
        receipt.update(terminal)
        receipt.update(
            {
                "schema": "phase_ttc_verified_nvme_stage_v1",
                "reused": reused,
                "ended_at": datetime.now(UTC).isoformat(),
                "wall_seconds": time.perf_counter() - started,
                "source_path_recorded": False,
                "destination_path_recorded": False,
            }
        )
        returncode = 0
    except Exception as error:
        receipt.update(
            {
                "error": f"{type(error).__name__}: {error}",
                "ended_at": datetime.now(UTC).isoformat(),
                "wall_seconds": time.perf_counter() - started,
            }
        )
    finally:
        atomic_json(args.receipt, receipt)
        print(json.dumps(receipt, indent=2, sort_keys=True))
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
