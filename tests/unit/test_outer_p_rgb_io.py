from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from operational.outer_comparator_preflight.p_rgb_io import (
    ExactDinoPReader,
    bind_exact_dino_p_reader,
)
from operational.outer_comparator_preflight.p_rgb_io_benchmark import batch_sha256


def _fixture(tmp_path: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    shards: list[dict[str, object]] = []
    for shard_id, start in enumerate((0, 3, 6)):
        ordinals = np.arange(start, start + 3, dtype=np.int64)
        tokens = np.asarray([f"token-{value}" for value in ordinals])
        targets = np.arange(start * 4, (start + 3) * 4, dtype=np.float16).reshape(3, 2, 2)
        valid = (targets.astype(np.int64) % 2 == 0)
        path = tmp_path / f"shard-{shard_id}.npz"
        np.savez_compressed(
            path,
            ordinals=ordinals,
            tokens=tokens,
            relation_targets=targets,
            relation_valid=valid,
        )
        shards.append({"start": start, "stop": start + 3, "path": str(path)})
        rows.extend(
            {"source_ordinal": int(value), "sample_token": f"token-{value}"}
            for value in ordinals
        )
    return rows, shards


def _digest(values: np.ndarray, valid: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(values).tobytes())
    digest.update(np.ascontiguousarray(valid).tobytes())
    return digest.hexdigest()


def test_exact_reader_preserves_nonmonotonic_order_dtype_and_hash(tmp_path: Path) -> None:
    rows, shards = _fixture(tmp_path)
    reader = ExactDinoPReader(rows, shards, max_cache_bytes=1024 * 1024)

    values, valid = reader.for_indices([8, 1, 7, 1, 4])

    expected_rows = []
    for index in (8, 1, 7, 1, 4):
        with np.load(shards[index // 3]["path"]) as payload:
            expected_rows.append(payload["relation_targets"][index % 3])
    expected_values = np.stack(expected_rows)
    expected_valid = (expected_values.astype(np.int64) % 2 == 0)
    assert values.dtype == np.float16
    assert valid.dtype == np.bool_
    assert np.array_equal(values, expected_values)
    assert np.array_equal(valid, expected_valid)
    assert _digest(values, valid) == _digest(expected_values, expected_valid)
    assert reader.load_count == 3
    assert reader.cache_bytes <= reader.max_cache_bytes


def test_exact_reader_is_byte_bounded_and_rejects_bad_token(tmp_path: Path) -> None:
    rows, shards = _fixture(tmp_path)
    with np.load(shards[0]["path"]) as payload:
        one_shard_bytes = sum(payload[name].nbytes for name in payload.files)
    reader = ExactDinoPReader(rows, shards, max_cache_bytes=one_shard_bytes)
    reader.for_indices([0, 3, 6])
    assert reader.cache_entries == 1
    assert reader.cache_bytes <= one_shard_bytes

    rows[0]["sample_token"] = "changed"
    changed = ExactDinoPReader(rows, shards, max_cache_bytes=one_shard_bytes)
    with pytest.raises(ValueError, match="identity"):
        changed.for_indices([0])


def test_exact_reader_checks_manifest_hash_on_first_shard_use(tmp_path: Path) -> None:
    rows, shards = _fixture(tmp_path)
    path = Path(str(shards[0]["path"]))
    shards[0]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    path.write_bytes(path.read_bytes() + b"changed")

    reader = ExactDinoPReader(rows, shards, max_cache_bytes=1024 * 1024)
    with pytest.raises(ValueError, match="hash mismatch"):
        reader.for_indices([0])


def test_instance_overlay_does_not_modify_sealed_class(tmp_path: Path) -> None:
    rows, shards = _fixture(tmp_path)

    class Source:
        def _dino_for_indices(self, indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
            raise AssertionError("legacy route called")

    original = Source._dino_for_indices
    source = Source()
    source.dataset = SimpleNamespace(rows=rows)
    source._dino_shards = shards
    source.identity = {"schema": "frozen"}

    reader = bind_exact_dino_p_reader(source, max_cache_bytes=1024 * 1024)
    values, valid = source._dino_for_indices([5, 2])

    assert values.shape == (2, 2, 2)
    assert valid.shape == values.shape
    assert reader.load_count == 2
    assert source.identity["dino_lookup_overlay"] == "exact_bisect_byte_lru_v1"
    assert Source._dino_for_indices is original


def test_batch_hash_binds_tensor_bytes_dtype_shape_and_token_order() -> None:
    batch = SimpleNamespace(
        events=torch.tensor([[1.0, 2.0]], dtype=torch.float32),
        sample_tokens=["a", "b"],
        sequence_ids=["s", "s"],
        track_ids=["x", "y"],
    )
    original = batch_sha256(batch)
    batch.sample_tokens = ["b", "a"]
    assert batch_sha256(batch) != original
    batch.sample_tokens = ["a", "b"]
    batch.events = batch.events.to(torch.float64)
    assert batch_sha256(batch) != original
