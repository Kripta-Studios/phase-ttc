#!/usr/bin/env python3
"""Exercise the official GARL visual_lhr import and forward on two admitted P rows."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from operational.outer_comparator_preflight.garl_p_epoch import (
    EXPECTED_RELEASE_COMMIT,
    VisualPCache,
    _sha256,
    validate_manifest,
    validate_release_config,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-root", required=True, type=Path)
    parser.add_argument("--cache-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=2, choices=(1, 2))
    args = parser.parse_args()
    release = args.release_root.resolve(strict=True)
    manifest_path = args.cache_manifest.resolve(strict=True)
    manifest = validate_manifest(manifest_path)
    commit = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={release.as_posix()}",
            "-C",
            str(release),
            "rev-parse",
            "HEAD",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    config_path = release / "configs/ablation/visual_lhr.yaml"
    if commit != EXPECTED_RELEASE_COMMIT:
        raise RuntimeError("GARL release commit differs from the epoch runner")
    config_receipt = validate_release_config(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["training_settings"]["batch_size"] = args.rows
    config["training_settings"]["num_threads"] = 0
    config["training_settings"]["total_epochs"] = 1
    sys.path.insert(0, str(release))
    from garl_ttc.engine.trainer import prepare_optimizer
    from garl_ttc.models import TTCNetwork

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    dataset = VisualPCache(manifest_path, manifest)
    samples = [dataset[index] for index in range(args.rows)]
    rgb = torch.stack([sample["rgb"] for sample in samples])
    ttc = torch.stack([sample["ttc"] for sample in samples])
    visible = torch.stack([sample["visible_height"] for sample in samples])
    model = TTCNetwork(config, is_train=True).cpu().train()
    optimizer, _ = prepare_optimizer(model, config)
    with torch.no_grad():
        outputs = model.forward_train(
            rgb.reshape(args.rows, 6, 128, 128),
            ttc,
            visible_height_target=visible,
            mask_target=None,
            use_mask_supervison=[False] * args.rows,
            epoch_idx=1,
        )
    losses = outputs[2]
    loss_values = {name: float(value.detach()) for name, value in losses.items()}
    if not loss_values or not all(math.isfinite(value) for value in loss_values.values()):
        raise RuntimeError("GARL CPU forward loss is missing or non-finite")
    receipt = {
        "schema": "phase_ttc_garl_cpu_forward_preflight_v1",
        "status": "PASS",
        "rows": args.rows,
        "manifest_sha256": _sha256(manifest_path),
        "release_commit": commit,
        "config_provenance": config_receipt,
        "torch": torch.__version__,
        "device": "cpu",
        "model": type(model).__name__,
        "optimizer": type(optimizer).__name__,
        "losses": loss_values,
        "tokens": [str(sample["sample_token"]) for sample in samples],
        "completed_at": datetime.now(UTC).isoformat(),
        "scope": "import and two-row P forward only; no selection or precision",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
