from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from operational.outer_comparator_preflight import garl_p_finalize as finalizer
from operational.outer_comparator_preflight.garl_p_visual_cache import (
    _canonical_sha256,
    _save_visual_shard,
)


def _record(sequence: str, token: str) -> dict[str, object]:
    return {
        "rgb_f16": np.zeros((2, 3, 128, 128), dtype=np.float16),
        "ttc_s": np.float32(1.0),
        "visible_height": np.ones(2, dtype=np.float32),
        "delta_t_s": np.float32(0.1),
        "sequence_id": sequence,
        "sample_token": token,
    }


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    tokens = ["a", "b", "c"]
    rows = pd.DataFrame({"sequence_id": ["s", "s", "s"], "sample_token": tokens})
    monkeypatch.setattr(finalizer, "load_exact_p_rows", lambda *args, **kwargs: rows)
    token_hash = hashlib.sha256(("\n".join(tokens) + "\n").encode()).hexdigest()
    split = tmp_path / "split.json"
    split.write_text(
        json.dumps(
            {
                "assignments": {"train": ["s"]},
                "expected_train_rows": 3,
                "sample_token_set_sha256": token_hash,
            }
        ),
        encoding="utf-8",
    )
    source = tmp_path / "source"
    (source / "data").mkdir(parents=True)
    (source / "annotations").mkdir()
    (source / "data/train.parquet").write_bytes(b"data")
    (source / "annotations/train.parquet").write_bytes(b"annotations")
    output = tmp_path / "cache"
    (output / "train").mkdir(parents=True)
    for index, shard_tokens in enumerate((tokens[:2], tokens[2:])):
        path = output / "train" / f"shard-{index:05d}.npz"
        digest = _save_visual_shard(path, [_record("s", t) for t in shard_tokens], 1)
        start = index * 2
        stop = start + len(shard_tokens)
        receipt = {
            "status": "COMPLETE",
            "index": index,
            "start": start,
            "stop": stop,
            "rows": len(shard_tokens),
            "path": f"train/shard-{index:05d}.npz",
            "bytes": path.stat().st_size,
            "sha256": digest,
            "tokens_sha256": _canonical_sha256(shard_tokens),
            "wall_seconds": 1.0,
            "workers": 1,
        }
        path.with_suffix(".json").write_text(json.dumps(receipt), encoding="utf-8")
    return source, split, output


def test_finalize_cache_reconciles_exact_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, split, output = _fixture(tmp_path, monkeypatch)
    manifest = finalizer.finalize_cache(
        garlttc_root=source, split_path=split, output_dir=output, shard_size=2
    )
    assert manifest["status"] == "COMPLETE"
    assert manifest["rows"] == 3
    assert len(manifest["shards"]) == 2
    assert (output / "manifest.json").is_file()


def test_finalize_cache_rejects_receipt_tamper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, split, output = _fixture(tmp_path, monkeypatch)
    receipt_path = output / "train/shard-00001.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    receipt["tokens_sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError, match="receipt or bytes differ"):
        finalizer.finalize_cache(
            garlttc_root=source, split_path=split, output_dir=output, shard_size=2
        )
