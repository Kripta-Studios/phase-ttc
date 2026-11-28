"""Budget a deterministic AV2 validation sample using public S3 listings only."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TypedDict
from urllib.parse import urlencode
from urllib.request import urlopen
from uuid import UUID
from xml.etree import ElementTree as ET

BUCKET = "https://argoverse.s3.amazonaws.com/"
PREFIX = "datasets/av2/sensor/val/"


class ObjectMetadata(TypedDict):
    """S3 object fields that can be obtained without opening the object."""

    key: str
    bytes: int
    etag: str | None


def pages(prefix: str, *, delimiter: str = "") -> Iterator[ET.Element]:
    """Yield ListObjectsV2 pages without retrieving any S3 object."""
    params = {"list-type": "2", "prefix": prefix}
    if delimiter:
        params["delimiter"] = delimiter
    while True:
        with urlopen(BUCKET + "?" + urlencode(params), timeout=60) as response:
            page = ET.fromstring(response.read())
        yield page
        if page.findtext("{*}IsTruncated") == "false":
            return
        token = page.findtext("{*}NextContinuationToken")
        if not token:
            raise ValueError("Incomplete S3 listing")
        params["continuation-token"] = token


def metadata(log_id: str) -> list[ObjectMetadata]:
    """List one front camera and the calibration, pose and annotation files."""
    root = PREFIX + log_id + "/"
    entries: list[ObjectMetadata] = []
    required = {
        "annotations.feather",
        "city_SE3_egovehicle.feather",
        "calibration/intrinsics.feather",
        "calibration/egovehicle_SE3_sensor.feather",
    }
    for suffix in ("", "calibration/", "sensors/cameras/ring_front_center/"):
        for page in pages(root + suffix, delimiter="/"):
            for item in page.findall("{*}Contents"):
                key = item.findtext("{*}Key") or ""
                if key.removeprefix(root) in required or (
                    suffix.startswith("sensors/") and key.endswith(".jpg")
                ):
                    entries.append(
                        {
                            "key": key,
                            "bytes": int(item.findtext("{*}Size") or "0"),
                            "etag": item.findtext("{*}ETag"),
                        }
                    )
    found = {entry["key"].removeprefix(root) for entry in entries}
    if not required <= found or not any(key.endswith(".jpg") for key in found):
        raise ValueError(f"Incomplete selective package for {log_id}: {required - found}")
    return sorted(entries, key=lambda entry: entry["key"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids = [
        str(UUID((prefix.text or "").removeprefix(PREFIX).strip("/")))
        for page in pages(PREFIX, delimiter="/")
        for prefix in page.findall("{*}CommonPrefixes/{*}Prefix")
    ]
    if len(ids) != len(set(ids)) or len(ids) < 64:
        raise ValueError("Insufficient or duplicate validation UUIDs")
    ids.sort(
        key=lambda uid: hashlib.sha256(("phase-ttc-av2-independent-v1\0" + uid).encode()).digest()
    )
    with ThreadPoolExecutor(4) as pool:
        jobs = {uid: pool.submit(metadata, uid) for uid in ids[:64]}
        logs = {uid: job.result() for uid, job in jobs.items()}
    inventory = {
        "scope": "Metadata-only budget by UUID; no physical-session reservation",
        "catalog_logs": len(ids),
        "bytes": sum(e["bytes"] for rows in logs.values() for e in rows),
        "objects": sum(map(len, logs.values())),
        "logs": logs,
    }
    payload = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    args.output.write_bytes(gzip.compress(payload, mtime=0))
    print(json.dumps({k: v for k, v in inventory.items() if k != "logs"}))


if __name__ == "__main__":
    main()
