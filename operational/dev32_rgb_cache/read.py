"""Role-scoped reads from the dev32 raw RGB cache, including mixed-role shards."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np

from operational.rgb_port.cache_prepare import CACHE_FIELDS
from operational.rgb_port.prepare import file_sha256


def selected_rows(
    path: Path, tokens: Sequence[str], indices: Sequence[int], fields: Collection[str]
) -> dict[str, np.ndarray]:
    """Read the selected NPY rows from an NPZ; indices may repeat or be unordered."""
    positions = np.asarray(indices, dtype=np.int64)
    if (
        positions.ndim != 1
        or not len(positions)
        or positions.min() < 0
        or positions.max() >= len(tokens)
    ):
        raise ValueError("invalid RGB cache row selection")
    if not fields or set(fields) - set(CACHE_FIELDS):
        raise ValueError("unknown RGB cache field")
    distinct, inverse = np.unique(positions, return_inverse=True)
    result = {}
    with zipfile.ZipFile(path) as arc:
        with arc.open("tokens.npy") as ids:
            if np.lib.format.read_array(ids, allow_pickle=False).tolist() != list(tokens):
                raise ValueError("RGB row identity mismatch")
        for field in fields:
            with arc.open(f"{field}.npy") as member:
                version = np.lib.format.read_magic(member)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(member)
                elif version == (2, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(member)
                else:
                    raise ValueError("unsupported NPY version")
                if fortran or dtype.hasobject or shape[0] != len(tokens):
                    raise ValueError("unsupported or misaligned RGB array")
                offset = member.tell()
                row_bytes = int(np.prod(shape[1:])) * dtype.itemsize
                values = np.empty((len(distinct), *shape[1:]), dtype=dtype)
                for i, idx in enumerate(distinct):
                    member.seek(offset + int(idx) * row_bytes)
                    block = member.read(row_bytes)
                    if len(block) != row_bytes:
                        raise ValueError("truncated RGB cache field")
                    values[i] = np.frombuffer(block, dtype=dtype).reshape(shape[1:])
                result[field] = values[inverse]
    return result


class RoleRGB:
    """Read selected public sensor observations within an explicit token allowlist."""

    def __init__(self, manifest: Path, port: Path, refit: Path, allowed: Collection[str]) -> None:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data["status"] != "COMPLETE" or data["schema"] != "dev32_lossless_rgb_inputs_v1":
            raise ValueError("invalid RGB input inventory")
        self.roots = {"original_port": port, "original_refit": refit, "new": manifest.parent}
        self.shards = data["shards"]
        self.allowed = frozenset(allowed)
        self.verified: set[int] = set()
        self.index = {
            t: (j, i)
            for j, s in enumerate(self.shards)
            for i, t in enumerate(s["tokens"])
            if t in self.allowed
        }
        if set(self.index) != self.allowed:
            raise ValueError("unknown tokens in requested role")

    def get(self, tokens: Sequence[str], fields: Collection[str]) -> dict[str, np.ndarray]:
        """Return one homogeneous T2 or T3 batch in requested order."""
        if not tokens or any(t not in self.allowed for t in tokens):
            raise ValueError("RGB request outside selected role")
        groups: dict[int, list[tuple[int, int]]] = {}
        for out, t in enumerate(tokens):
            j, idx = self.index[t]
            groups.setdefault(j, []).append((out, idx))
        if len({self.shards[j]["T"] for j in groups}) != 1:
            raise ValueError("RGB batch mixes T2/T3")
        result = {}
        for j, pairs in groups.items():
            shard = self.shards[j]
            path = self.roots[shard["root"]] / shard["path"].replace("\\", "/")
            if j not in self.verified:
                if file_sha256(path) != shard["sha256"]:
                    raise ValueError("RGB data checksum mismatch")
                self.verified.add(j)
            out, idx = zip(*pairs, strict=True)
            values = selected_rows(path, shard["tokens"], idx, fields)
            for k, v in values.items():
                if k not in result:
                    result[k] = np.empty((len(tokens), *v.shape[1:]), dtype=v.dtype)
                result[k][list(out)] = v
        return result
