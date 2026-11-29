"""Verify exact pre-existing formatter debt, then check every other Python file."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=False, capture_output=True, text=True)


def _reported_paths(output: str) -> set[str]:
    prefix = "Would reformat: "
    return {
        line[len(prefix) :].replace("\\", "/")
        for line in output.splitlines()
        if line.startswith(prefix)
    }


def _load_manifest(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line or line.startswith("#"):
            continue
        try:
            blob, relative = line.split("\t")
        except ValueError as error:
            raise ValueError(f"malformed grandfather row {line_number}") from error
        if relative in result or not relative.endswith(".py") or "*" in relative:
            raise ValueError(f"invalid grandfather path on row {line_number}: {relative}")
        result[relative] = blob
    if not result:
        raise ValueError("empty formatter grandfather manifest")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(".github/ruff-format-grandfather.tsv"),
    )
    args = parser.parse_args()
    entries = _load_manifest(args.manifest)

    mismatches: dict[str, dict[str, str]] = {}
    for relative, expected in entries.items():
        path = Path(relative)
        if not path.is_file():
            mismatches[relative] = {"expected": expected, "actual": "MISSING"}
            continue
        actual = _run(["git", "hash-object", relative]).stdout.strip()
        if actual != expected:
            mismatches[relative] = {"expected": expected, "actual": actual}
    if mismatches:
        print(json.dumps({"grandfather_hash_mismatches": mismatches}, indent=2))
        return 1

    paths = sorted(entries)
    debt = _run([sys.executable, "-m", "ruff", "format", "--check", *paths])
    reported = _reported_paths(debt.stdout + debt.stderr)
    if reported != set(paths):
        print(
            json.dumps(
                {
                    "grandfather_contract_changed": {
                        "no_longer_reported": sorted(set(paths) - reported),
                        "unexpected": sorted(reported - set(paths)),
                    }
                },
                indent=2,
            )
        )
        return 1

    exclusion = "extend-exclude = " + json.dumps(paths)
    current = subprocess.run(
        [sys.executable, "-m", "ruff", "format", "--check", ".", "--config", exclusion],
        check=False,
    )
    if current.returncode:
        return current.returncode
    print(f"Verified {len(paths)} hash-bound formatter grandfather paths")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
