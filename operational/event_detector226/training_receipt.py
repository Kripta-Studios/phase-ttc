"""Build the CPU-only scientific input/training receipt for event_detector226."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256(path),
    }


def collision_counts(boxes: np.ndarray, mirrored: bool) -> dict[str, int]:
    assignments = 0
    unique_cells = 0
    overwritten = 0
    collision_cells = 0
    frames_with_collisions = 0
    for frame in boxes:
        occupancy: dict[tuple[int, int], int] = {}
        for x1, y1, x2, y2 in frame:
            if x2 <= x1 or y2 <= y1:
                continue
            if mirrored:
                x1, x2 = 1279 - x2, 1279 - x1
            # This is algebraically identical to targets() in train.py:
            # native-pixel box center divided by the 16-pixel output stride.
            cx, cy = (x1 + x2) / 32, (y1 + y2) / 32
            cell = (int(np.clip(cy, 0, 44)), int(np.clip(cx, 0, 79)))
            occupancy[cell] = occupancy.get(cell, 0) + 1
        frame_overwrites = sum(count - 1 for count in occupancy.values())
        assignments += sum(occupancy.values())
        unique_cells += len(occupancy)
        overwritten += frame_overwrites
        collision_cells += sum(count > 1 for count in occupancy.values())
        frames_with_collisions += frame_overwrites > 0
    return {
        "valid_box_assignments": assignments,
        "unique_positive_cells": unique_cells,
        "overwritten_targets": overwritten,
        "collision_cells": collision_cells,
        "frames_with_collisions": frames_with_collisions,
    }


def add_counts(total: dict[str, int], row: dict[str, int]) -> None:
    for key, value in row.items():
        total[key] = total.get(key, 0) + value


def h5_identity(
    eap_root: Path, sequence_id: str, manifest_files: dict[str, Any]
) -> dict[str, Any]:
    relative = f"data/train/{sequence_id}/events.h5"
    path = eap_root / relative
    declared = manifest_files.get(relative)
    if not path.is_file():
        raise FileNotFoundError(path)
    stat = path.stat()
    row: dict[str, Any] = {
        "path": str(path.resolve()),
        "size_bytes_stat": stat.st_size,
        "mtime_ns_stat": stat.st_mtime_ns,
        "file_id_stat": {"st_dev": stat.st_dev, "st_ino": stat.st_ino},
        "content_hash_recomputed": False,
        "identity_method": "prior_primary_manifest_sha256_plus_local_stat",
    }
    if declared is None:
        row["identity_method"] = "local_stat_only_no_prior_hash"
        row["prior_manifest"] = None
        row["size_matches_prior_manifest"] = None
    else:
        row["prior_manifest"] = declared
        row["size_matches_prior_manifest"] = stat.st_size == declared["size_bytes"]
    return row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--eap", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--train-script", type=Path, required=True)
    parser.add_argument("--data-script", type=Path, required=True)
    parser.add_argument("--h5-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    training = json.loads(args.training.read_text(encoding="utf-8"))
    expected: dict[str, str] = training["input_sha256"]
    if len(expected) != 32:
        raise ValueError(f"training receipt must bind exactly 32 inputs, got {len(expected)}")
    manifest_payload = json.loads(args.h5_manifest.read_text(encoding="utf-8"))
    manifest_files: dict[str, Any] = manifest_payload["files"]

    cache_rows: dict[str, Any] = {}
    sequence_ids: list[str] = []
    for relative, expected_hash in sorted(expected.items()):
        path = args.cache / Path(relative)
        actual_hash = sha256(path)
        with np.load(path, allow_pickle=False) as cache:
            keys = sorted(cache.files)
            shapes = {key: list(cache[key].shape) for key in ("boxes", "times", "ends")}
            dtypes = {key: str(cache[key].dtype) for key in ("boxes", "times", "ends")}
        stat = path.stat()
        cache_rows[relative] = {
            "path": str(path.resolve()),
            "size_bytes": stat.st_size,
            "sha256_expected_training_json": expected_hash,
            "sha256_actual": actual_hash,
            "sha256_matches": actual_hash == expected_hash,
            "npz_keys": keys,
            "audited_non_image_shapes": shapes,
            "audited_non_image_dtypes": dtypes,
        }
        sequence_ids.append(path.stem)
    if not all(row["sha256_matches"] for row in cache_rows.values()):
        raise ValueError("one or more cache inputs differ from training.json")

    collisions: dict[str, Any] = {}
    totals: dict[str, dict[str, int]] = {"normal": {}, "mirrored": {}}
    train_relatives = sorted(key for key in expected if key.startswith("train/"))
    for relative in train_relatives:
        path = args.cache / relative
        with np.load(path, allow_pickle=False) as cache:
            boxes = cache["boxes"]
            frames = len(cache["times"])
            normal = collision_counts(boxes, mirrored=False)
            mirrored = collision_counts(boxes, mirrored=True)
        collisions[path.stem] = {
            "frames": frames,
            "normal": normal,
            "mirrored": mirrored,
        }
        add_counts(totals["normal"], normal)
        add_counts(totals["mirrored"], mirrored)

    h5_rows = {
        sequence_id: h5_identity(args.eap, sequence_id, manifest_files)
        for sequence_id in sorted(sequence_ids)
    }
    if not all(
        row["size_matches_prior_manifest"] is not False for row in h5_rows.values()
    ):
        raise ValueError("one or more local HDF5 sizes differ from the primary manifest")

    artifacts = {
        "protocol": file_record(args.protocol),
        "train_script": file_record(args.train_script),
        "data_script": file_record(args.data_script),
        "weights": file_record(args.model),
        "proposals": file_record(args.proposals),
        "training_json": file_record(args.training),
        "h5_primary_manifest": file_record(args.h5_manifest),
        "receipt_script": file_record(Path(__file__)),
    }
    seals = {
        "training_script_matches_training_json": artifacts["train_script"]["sha256"]
        == training["script_sha256"],
        "proposals_match_training_json": artifacts["proposals"]["sha256"]
        == training["proposals_sha256"],
        "all_32_cache_hashes_match_training_json": True,
        "all_32_h5_local_sizes_match_primary_manifest": all(
            row["size_matches_prior_manifest"] is True for row in h5_rows.values()
        ),
    }
    if not all(seals.values()):
        raise ValueError(f"sealed artifact check failed: {seals}")

    command = " ".join(
        [
            sys.executable,
            str(Path(__file__)),
            "--cache",
            str(args.cache),
            "--eap",
            str(args.eap),
            "--training",
            str(args.training),
            "--model",
            str(args.model),
            "--proposals",
            str(args.proposals),
            "--protocol",
            str(args.protocol),
            "--train-script",
            str(args.train_script),
            "--data-script",
            str(args.data_script),
            "--h5-manifest",
            str(args.h5_manifest),
            "--output",
            str(args.output),
        ]
    )
    receipt = {
        "schema_version": "event_detector226_training_receipt_v1",
        "created_utc": datetime.now(UTC).isoformat(),
        "scope": {
            "experiment": "event_detector226",
            "purpose": "scientific receipt for fixed detector inputs and training artifacts",
            "ttc_development_values_opened": False,
            "gpu_used_by_receipt": False,
            "parity_and_latency_included": False,
        },
        "reproduction_command": command,
        "paths": {
            "cache_root": str(args.cache.resolve()),
            "eap_root": str(args.eap.resolve()),
            "output": str(args.output.resolve()),
        },
        "training_run": training,
        "sealed_artifacts": artifacts,
        "integrity_seals": seals,
        "cache_integrity": {
            "expected_count": 32,
            "verified_count": len(cache_rows),
            "files": cache_rows,
        },
        "stride16_target_collisions": {
            "definition": (
                "overwritten_targets=sum(max(0,n_boxes_in_output_cell-1)); mirrors "
                "train.py's last-write-wins center target assignment"
            ),
            "output_grid": [45, 80],
            "native_stride_pixels": 16,
            "per_train_sequence": collisions,
            "totals": totals,
        },
        "source_hdf5_identity": {
            "policy": (
                "Do not hash hundreds of GB: bind prior SHA-256 from the primary public "
                "manifest and verify local size/stat. No HDF5 dataset was opened."
            ),
            "primary_manifest_repository": manifest_payload.get("repository"),
            "primary_manifest_revision": manifest_payload.get("revision"),
            "files": h5_rows,
        },
        "receipt_environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "os_name": os.name,
        },
        "determinism_limitation": (
            "The seed, code and byte-identical inputs are sealed, but train.py does not "
            "enable torch deterministic algorithms or deterministic cuDNN settings. Its "
            "CUDA/BF16 kernels, reductions and optimizer execution may vary across GPU, "
            "driver, CUDA, cuDNN or PyTorch versions; exact weight-byte reproduction is "
            "therefore not claimed. The archived weights/proposals are the authoritative run."
        ),
        "label_access_boundary": (
            "This receipt reads NPZ archive metadata and boxes/times/ends only. It does not "
            "read development TTC values, TTC labels, HDF5 contents, or panel box labels."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "seals": seals, "collisions": totals}))


if __name__ == "__main__":
    main()
