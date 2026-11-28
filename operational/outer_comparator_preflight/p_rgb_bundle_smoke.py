"""CPU-only, label-free smoke check for a verified portable P RGB bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from operational.outer_comparator_preflight.p_rgb_linux import make_portable_p_source


def _tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _tokens_sha256(tokens: list[str]) -> str:
    digest = hashlib.sha256()
    for token in tokens:
        digest.update(token.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    source = make_portable_p_source(args.bundle_root, args.receipt)
    selected: list[int] = []
    for count in (2, 3):
        matches = np.flatnonzero(source.frame_counts == count)
        if len(matches) == 0:
            raise ValueError(f"portable P source has no T{count} row")
        selected.append(int(matches[0]))
    batches = [source.batch([index], "rgb") for index in selected]
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU smoke unexpectedly initialized CUDA")
    if any(batch.events.device.type != "cpu" for batch in batches):
        raise RuntimeError("CPU smoke produced a non-CPU tensor")

    print(
        json.dumps(
            {
                "status": "PASS",
                "role": source.identity["role"],
                "population_size": source.population_size,
                "frame_counts": [int(source.frame_counts[index]) for index in selected],
                "event_shapes": [list(batch.events.shape) for batch in batches],
                "dino_shapes": [
                    list(batch.dinov3_relation_targets.shape) for batch in batches
                ],
                "event_sha256": [_tensor_sha256(batch.events) for batch in batches],
                "dino_sha256": [
                    _tensor_sha256(batch.dinov3_relation_targets) for batch in batches
                ],
                "tokens_sha256": [
                    _tokens_sha256(batch.sample_tokens) for batch in batches
                ],
                "cuda_initialized": torch.cuda.is_initialized(),
                "portable_path_map": source.identity["portable_path_map"],
                "targets_reported": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
