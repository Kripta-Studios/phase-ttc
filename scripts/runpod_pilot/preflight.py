#!/usr/bin/env python3
"""Offline-safe import and bundle-integrity preflight for the Runpod pilot."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path

EXPECTED = {"python": (3, 11), "torch": "2.11.0+cu128", "torchvision": "0.26.0+cu128"}
GARL_COMMIT = "256661242b8a7f5e56aa3c1c02348b30f6e89de6"
GARL_CONFIG_SHA256 = "ff09557e8526c94b1a654d03e4291adb0dfa8e0e1877ff6709a56e6b45af12b4"
IMPORTS = (
    "e_jepa_ttc",
    "operational.independent_refit.fitter",
    "operational.outer_comparator_preflight.r_a5_inner_epoch",
    "operational.rgb_port.recipe",
    "operational.rgb_port.run",
    "operational.rgb_port.train_producers",
    "operational.rgb_port_revision.loss",
)
OPTIONAL_ENTRYPOINTS = (
    "operational.outer_comparator_preflight.p_rgb_linux",
    "operational.outer_comparator_preflight.garl_p_epoch",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(root: Path) -> int:
    count = 0
    for line in (root / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"bundle member differs: {relative}")
        count += 1
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=Path.cwd())
    parser.add_argument("--require-final-entrypoints", action="store_true")
    parser.add_argument("--garl-release-root", type=Path)
    args = parser.parse_args()
    root = args.bundle_root.resolve(strict=True)
    if sys.version_info[:2] != EXPECTED["python"]:
        raise RuntimeError(f"Python 3.11 required, observed {platform.python_version()}")
    members = verify_manifest(root)
    imported = []
    for module in IMPORTS:
        importlib.import_module(module)
        imported.append(module)
    missing_optional = []
    for module in OPTIONAL_ENTRYPOINTS:
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as error:
            if error.name != module:
                raise
            missing_optional.append(module)
        else:
            imported.append(module)
    if args.require_final_entrypoints and missing_optional:
        raise RuntimeError(f"final coordinated entrypoints are missing: {missing_optional}")
    torch = importlib.import_module("torch")
    torchvision = importlib.import_module("torchvision")
    if torch.__version__ != EXPECTED["torch"] or torchvision.__version__ != EXPECTED["torchvision"]:
        raise RuntimeError(
            "locked CUDA runtime differs: "
            f"torch={torch.__version__} torchvision={torchvision.__version__}"
        )
    garl_release = None
    if args.garl_release_root is not None:
        garl_release = args.garl_release_root.resolve(strict=True)
        commit = subprocess.run(
            ["git", "-C", str(garl_release), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if commit != GARL_COMMIT:
            raise RuntimeError(f"Garl release commit differs: {commit}")
        config = garl_release / "configs/ablation/visual_lhr.yaml"
        if not config.is_file() or sha256(config) != GARL_CONFIG_SHA256:
            raise RuntimeError("Garl visual_lhr config is missing or changed")
        sys.path.insert(0, str(garl_release))
        trainer = importlib.import_module("garl_ttc.engine.trainer")
        if not callable(getattr(trainer, "prepare_optimizer", None)):
            raise RuntimeError("Garl prepare_optimizer import contract differs")
    result = {
        "status": "PASS" if not missing_optional else "PASS_BASE_PENDING_COORDINATED_ENTRYPOINTS",
        "manifest_members": members,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "expected_runtime": EXPECTED,
        "imports": imported,
        "missing_optional": missing_optional,
        "garl_release_verified": garl_release is not None,
        "cuda_initialized": False,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
