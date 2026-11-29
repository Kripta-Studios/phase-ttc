"""Verify subset access across source shards and temporal batch boundaries."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from operational.dev32_rgb_cache.read import RoleRGB


def test_reads_only_allowed_tokens_and_preserves_order(tmp_path: Path) -> None:
    shards = []
    for j, tokens in enumerate([["a", "b", "c"], ["d"], ["e"]]):
        path = tmp_path / f"{j}.npz"
        times = np.arange(len(tokens) * 2).reshape(-1, 2) + 20 * j
        np.savez_compressed(path, tokens=tokens, frame_times_us=times)
        shards.append(
            dict(
                root="new",
                path=path.name,
                tokens=tokens,
                T=3 if j == 2 else 2,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(dict(status="COMPLETE", schema="dev32_lossless_rgb_inputs_v1", shards=shards))
    )
    reader = RoleRGB(manifest, tmp_path, tmp_path, {"a", "c", "d", "e"})
    got = reader.get(["c", "d", "c", "a"], ["frame_times_us"])
    np.testing.assert_array_equal(got["frame_times_us"], [[4, 5], [20, 21], [4, 5], [0, 1]])
    with pytest.raises(ValueError, match="outside"):
        reader.get(["b"], ["frame_times_us"])
    with pytest.raises(ValueError, match="mixes"):
        reader.get(["a", "e"], ["frame_times_us"])
