"""Extract exact dev32 RGB into a bounded-RAM compact memmap."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _root(name: str, manifest: Path, port: Path, refit: Path) -> Path:
    return {"new": manifest.parent, "original_port": port, "original_refit": refit}[name]


def luminance32(frames: np.ndarray) -> np.ndarray:
    """Return three right-aligned 32x32 BT.601 luminance frames."""
    value = np.asarray(frames, dtype=np.uint8)
    if value.ndim != 4 or value.shape[1] != 3 or value.shape[0] not in (2, 3):
        raise ValueError(f"unexpected RGB tensor {value.shape}")
    out = np.zeros((3, 32, 32), dtype=np.uint8)
    for destination, frame in zip(range(3 - len(value), 3), value, strict=True):
        rgb = frame.transpose(1, 2, 0).astype(np.float32)
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        out[destination] = np.rint(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)).astype(
            np.uint8
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--s7-predictions", type=Path, required=True)
    parser.add_argument("--geometry-inputs", type=Path, required=True)
    parser.add_argument("--port-root", type=Path, required=True)
    parser.add_argument("--refit-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if (
        manifest.get("schema") != "dev32_lossless_rgb_inputs_v1"
        or manifest.get("status") != "COMPLETE"
    ):
        raise ValueError("RGB manifest is not complete")
    with np.load(args.s7_predictions, allow_pickle=False) as source:
        tokens = source["sample_token"].astype(str)
        groups = source["sequence_id"].astype(str)
        folds = np.asarray(source["fold"], dtype=np.int64)
    with np.load(args.geometry_inputs, allow_pickle=False) as source:
        geometry_tokens = source["sample_token"].astype(str)
        raw = np.asarray(source["clean_geometry_raw"], dtype=np.float64)
    if len(tokens) != 69_448 or len(set(tokens.tolist())) != len(tokens):
        raise ValueError("S7 input is not exact unique dev32")
    geometry_index = {token: i for i, token in enumerate(geometry_tokens.tolist())}
    positions = np.asarray([geometry_index[token] for token in tokens], dtype=np.int64)
    from operational.phase_geometry.geometry import learned_inputs

    geometry = learned_inputs(raw[positions])
    n = len(tokens) if args.limit is None else min(args.limit, len(tokens))
    selected = {token: i for i, token in enumerate(tokens[:n].tolist())}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    images_path = args.output_dir / "images_uint8.npy"
    images = np.lib.format.open_memmap(images_path, mode="w+", dtype=np.uint8, shape=(n, 3, 32, 32))
    covered = np.zeros(n, dtype=bool)
    opened = 0
    started = time.perf_counter()
    for shard in manifest["shards"]:
        wanted = [
            (local, selected[token])
            for local, token in enumerate(shard["tokens"])
            if token in selected
        ]
        if not wanted:
            continue
        path = _root(shard["root"], args.manifest, args.port_root, args.refit_root) / shard["path"]
        # Exactly one np.load per shard; NPZ CRC plus token identity protects row alignment.
        with np.load(path, allow_pickle=False) as archive:
            stored_tokens = archive["tokens"].astype(str)
            rgb = archive["rgb_uint8"]
            for local, output in wanted:
                if stored_tokens[local] != tokens[output]:
                    raise ValueError(f"token mismatch in {path}")
                images[output] = luminance32(rgb[local])
                covered[output] = True
        opened += 1
    images.flush()
    del images
    if not covered.all():
        raise ValueError(f"RGB coverage incomplete: {int(covered.sum())}/{n}")
    np.savez_compressed(
        args.output_dir / "metadata.npz",
        sample_token=tokens[:n],
        sequence_id=groups[:n],
        fold=folds[:n],
        geometry=geometry[:n],
    )
    metadata_path = args.output_dir / "metadata.npz"
    receipt = {
        "schema": "phase_ttc_compact_rgb_inputs_v1",
        "status": "COMPLETE",
        "rows": n,
        "full_population": n == 69_448,
        "shards_opened_once": opened,
        "images_shape": [n, 3, 32, 32],
        "images_dtype": "uint8",
        "padding": "T2 is right-aligned with a zero oldest plane; T3 uses all planes",
        "manifest_sha256": sha256(args.manifest),
        "s7_predictions_sha256": sha256(args.s7_predictions),
        "geometry_inputs_sha256": sha256(args.geometry_inputs),
        "elapsed_s": time.perf_counter() - started,
        "files_sha256": {
            "images_uint8.npy": sha256(images_path),
            "metadata.npz": sha256(metadata_path),
        },
        "labels_loaded": False,
        "test12_opened": False,
    }
    (args.output_dir / "RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
