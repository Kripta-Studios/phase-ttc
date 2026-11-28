"""Publish a verified partial GARL cache via same-filesystem hard links."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.source / "manifest.partial.json").read_text(encoding="utf-8"))
    args.destination.mkdir(parents=True, exist_ok=True)
    created = 0
    reused = 0
    for receipt in manifest["shards"]:
        index = int(receipt["index"])
        for suffix in (".npz", ".json"):
            source = args.source / "train" / f"shard-{index:05d}{suffix}"
            destination = args.destination / source.name
            if destination.exists():
                if not destination.is_file() or _sha256(destination) != _sha256(source):
                    raise ValueError(f"existing destination differs: {destination}")
                reused += 1
            else:
                os.link(source, destination)
                created += 1
    linked = 0
    for receipt in manifest["shards"]:
        index = int(receipt["index"])
        source = args.source / "train" / f"shard-{index:05d}.npz"
        destination = args.destination / source.name
        if _sha256(destination) != receipt["sha256"]:
            raise ValueError(f"published NPZ hash differs: {destination}")
        sidecar = args.destination / f"shard-{index:05d}.json"
        if json.loads(sidecar.read_text(encoding="utf-8")) != receipt:
            raise ValueError(f"published sidecar differs: {sidecar}")
        linked += int(source.stat().st_ino == destination.stat().st_ino)
    print(
        json.dumps(
            {
                "status": "PASS",
                "destination": str(args.destination),
                "created": created,
                "reused_identical": reused,
                "npz_verified": len(manifest["shards"]),
                "sidecars_verified": len(manifest["shards"]),
                "hardlinked_npz": linked,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
