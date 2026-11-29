"""Closed-chain verification for compact RGB inputs and frozen sources."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_bundle(
    protocol_path: Path,
    preparation_path: Path,
    inputs_dir: Path,
    manifest_path: Path,
    geometry_path: Path,
    s7_path: Path,
) -> dict[str, Any]:
    """Verify every frozen source and generated compact input before training."""
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
    source_dir = Path(__file__).parent
    for name in ("train.py", "model.py", "verify.py"):
        if sha256(source_dir / name) != preparation["source_sha256"][name]:
            raise ValueError(f"training source hash mismatch: {name}")
    expected_sources = {
        manifest_path: protocol["inputs"]["rgb_manifest_sha256"],
        geometry_path: protocol["inputs"]["geometry_sha256"],
        s7_path: protocol["inputs"]["control_truth_folds_sha256"],
    }
    for path, expected in expected_sources.items():
        if sha256(path) != expected:
            raise ValueError(f"frozen source hash mismatch: {path}")
    for name in ("images_uint8.npy", "metadata.npz", "RECEIPT.json"):
        path = inputs_dir / name
        record = preparation["files"][f"operational/compact_rgb_outer/run/inputs/{name}"]
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"compact input mismatch: {name}")
    receipt = json.loads((inputs_dir / "RECEIPT.json").read_text(encoding="utf-8"))
    if (
        receipt["rows"] != 69_448
        or not receipt["full_population"]
        or receipt["manifest_sha256"] != expected_sources[manifest_path]
        or receipt["geometry_inputs_sha256"] != expected_sources[geometry_path]
        or receipt["s7_predictions_sha256"] != expected_sources[s7_path]
        or receipt["labels_loaded"]
        or receipt["test12_opened"]
    ):
        raise ValueError("compact extraction receipt violates frozen contract")
    return {"protocol": protocol, "preparation": preparation, "receipt": receipt}
