from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from operational.outer_comparator_preflight.garl_remote_download import publish_verified_batch


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(root: Path, index: int = 48) -> Path:
    train = root / "train"
    train.mkdir(parents=True)
    npz = train / f"shard-{index:05d}.npz"
    tokens = ["a", "b"]
    np.savez_compressed(
        npz,
        rgb_f16=np.zeros((2, 2, 3, 2, 2), dtype=np.float16),
        ttc_s=np.ones(2, dtype=np.float32),
        visible_height=np.ones((2, 2), dtype=np.float32),
        delta_t_s=np.ones(2, dtype=np.float32),
        sequence_id=np.asarray(["s", "s"]),
        sample_token=np.asarray(tokens),
    )
    canonical = json.dumps(tokens, sort_keys=True, separators=(",", ":")).encode()
    (train / f"shard-{index:05d}.json").write_text(
        json.dumps(
            {
                "status": "COMPLETE",
                "index": index,
                "start": index * 256,
                "stop": index * 256 + 2,
                "rows": 2,
                "path": f"train/shard-{index:05d}.npz",
                "bytes": npz.stat().st_size,
                "sha256": _sha(npz),
                "tokens_sha256": hashlib.sha256(canonical).hexdigest(),
                "wall_seconds": 1.0,
                "workers": 1,
            }
        ),
        encoding="utf-8",
    )
    return train


def test_publish_verified_batch_validates_and_moves_sidecar_last(tmp_path: Path) -> None:
    staging = _fixture(tmp_path / "incoming")
    destination = tmp_path / "cache" / "train"
    receipt = publish_verified_batch(staging, destination, start=48, stop=49)

    assert receipt["status"] == "COMPLETE"
    assert receipt["indices"] == [48]
    assert (destination / "shard-00048.npz").is_file()
    assert (destination / "shard-00048.json").is_file()
    assert not (staging / "shard-00048.npz").exists()


def test_publish_refuses_nonmatching_existing_file(tmp_path: Path) -> None:
    staging = _fixture(tmp_path / "incoming")
    destination = tmp_path / "cache" / "train"
    destination.mkdir(parents=True)
    (destination / "shard-00048.npz").write_bytes(b"different")

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        publish_verified_batch(staging, destination, start=48, stop=49)
