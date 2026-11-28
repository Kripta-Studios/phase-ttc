"""Exact, instance-scoped DINO shard lookup overlay for future P-only RGB fits."""

from __future__ import annotations

import bisect
import hashlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray


class _Dataset(Protocol):
    rows: Sequence[Mapping[str, object]]


class DinoPSource(Protocol):
    """Minimum sealed RGBProducerSource surface used by the overlay."""

    dataset: _Dataset
    _dino_shards: Sequence[Mapping[str, object]]
    identity: dict[str, Any]

    def _dino_for_indices(
        self, indices: Sequence[int]
    ) -> tuple[NDArray[Any], NDArray[Any]]: ...


class ExactDinoPReader:
    """Binary shard lookup plus a byte-bounded LRU, preserving legacy arrays exactly."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, object]],
        shards: Sequence[Mapping[str, object]],
        *,
        max_cache_bytes: int = 64 * 1024**2,
    ) -> None:
        if max_cache_bytes <= 0:
            raise ValueError("DINO cache capacity must be positive")
        self.rows = rows
        self.shards = tuple(shards)
        self.max_cache_bytes = int(max_cache_bytes)
        starts = [int(shard["start"]) for shard in self.shards]
        stops = [int(shard["stop"]) for shard in self.shards]
        if (
            not self.shards
            or any(stop <= start for start, stop in zip(starts, stops, strict=True))
            or any(right < left for left, right in zip(stops[:-1], starts[1:], strict=True))
        ):
            raise ValueError("DINO shards must be sorted, positive and non-overlapping")
        self._starts = tuple(starts)
        self._cache: OrderedDict[
            str, tuple[dict[str, NDArray[Any]], int]
        ] = OrderedDict()
        self.cache_bytes = 0
        self.load_count = 0

    @property
    def cache_entries(self) -> int:
        """Number of resident decompressed shards."""
        return len(self._cache)

    def _shard(self, ordinal: int) -> Mapping[str, object]:
        position = bisect.bisect_right(self._starts, int(ordinal)) - 1
        if position < 0:
            raise ValueError(f"no generic-DINO shard covers source ordinal {ordinal}")
        shard = self.shards[position]
        if not int(shard["start"]) <= ordinal < int(shard["stop"]):
            raise ValueError(f"no generic-DINO shard covers source ordinal {ordinal}")
        return shard

    def _load(self, shard: Mapping[str, object]) -> dict[str, NDArray[Any]]:
        key = str(shard["path"])
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached[0]
        expected_sha256 = shard.get("sha256")
        if expected_sha256 is not None:
            digest = hashlib.sha256()
            with Path(key).open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != str(expected_sha256):
                raise ValueError(f"generic-DINO shard hash mismatch: {Path(key).name}")
        with np.load(Path(key), allow_pickle=False) as payload:
            stored = {name: payload[name] for name in payload.files}
        size = sum(array.nbytes for array in stored.values())
        self._cache[key] = (stored, size)
        self.cache_bytes += size
        self.load_count += 1
        while self.cache_bytes > self.max_cache_bytes and len(self._cache) > 1:
            _, (_, stale_size) = self._cache.popitem(last=False)
            self.cache_bytes -= stale_size
        return stored

    def for_indices(
        self, indices: Sequence[int]
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Return legacy DINO arrays in the caller's exact index order."""
        values: list[NDArray[Any]] = []
        valid: list[NDArray[Any]] = []
        for index in indices:
            row = self.rows[int(index)]
            ordinal = int(row["source_ordinal"])
            shard = self._shard(ordinal)
            stored = self._load(shard)
            local = ordinal - int(shard["start"])
            if int(stored["ordinals"][local]) != ordinal or str(
                stored["tokens"][local]
            ) != str(row["sample_token"]):
                raise ValueError("generic-DINO shard row identity mismatch")
            values.append(stored["relation_targets"][local])
            valid.append(stored["relation_valid"][local])
        return np.stack(values), np.stack(valid)


def bind_exact_dino_p_reader(
    source: DinoPSource, *, max_cache_bytes: int = 64 * 1024**2
) -> ExactDinoPReader:
    """Bind the exact overlay to one source instance; never modify the sealed class."""
    reader = ExactDinoPReader(
        source.dataset.rows,
        source._dino_shards,
        max_cache_bytes=max_cache_bytes,
    )
    source._dino_for_indices = reader.for_indices  # type: ignore[method-assign]
    source.identity = {
        **source.identity,
        "dino_lookup_overlay": "exact_bisect_byte_lru_v1",
        "dino_lookup_max_cache_bytes": int(max_cache_bytes),
    }
    return reader


__all__ = ["DinoPSource", "ExactDinoPReader", "bind_exact_dino_p_reader"]
