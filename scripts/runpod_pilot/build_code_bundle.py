#!/usr/bin/env python3
"""Build the deterministic, code-only PHASE-TTC Runpod pilot bundle."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

BUNDLE_NAME = "phase_ttc_runpod_pilot_code"
STATIC_FILES = (
    ".python-version",
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "configs/rgb_port/producers.json",
    "docs/sota_20261121/matched_outer/PROTOCOL.json",
    "docs/detection_local_20261029/evidence/deformable_detr_LICENSE.txt",
    "docs/sota_20261121/outer_comparator_preflight/GARL_P_EPOCH_CONFIG.json",
    "docs/sota_20261121/outer_comparator_preflight/GARL_P_SPLIT.json",
    "docs/sota_20261121/outer_comparator_preflight/R_A5_HISTORICAL_STEP_PARITY.json",
    "docs/sota_20261121/outer_comparator_preflight/RUNPOD_PILOT.md",
    "scripts/runpod_pilot/build_code_bundle.py",
    "scripts/runpod_pilot/garl_cpu_preflight.py",
    "scripts/runpod_pilot/preflight.py",
    "scripts/runpod_pilot/preflight.sh",
    "scripts/runpod_pilot/run_batch.py",
    "scripts/runpod_pilot/run_batch.sh",
    "scripts/runpod_pilot/run_garl_p_pilot.sh",
    "scripts/runpod_pilot/run_garl_standalone.sh",
    "scripts/runpod_pilot/run_r_a5_pilot.sh",
    "scripts/runpod_pilot/run_r_a5_standalone.py",
    "scripts/runpod_pilot/run_r_a5_standalone.sh",
    "scripts/runpod_pilot/stage_tree.py",
)
CODE_TREES = (
    "src/e_jepa_ttc",
    "operational/outer_comparator_preflight",
    "operational/rgb_port",
    "operational/rgb_port_revision",
    "operational/independent_refit",
)
DENIED_SUFFIXES = {
    ".ckpt",
    ".h5",
    ".hdf5",
    ".jpeg",
    ".jpg",
    ".mov",
    ".mp4",
    ".npy",
    ".npz",
    ".parquet",
    ".pem",
    ".png",
    ".pt",
    ".pth",
    ".tar",
    ".zip",
}
DENIED_TOP_LEVEL = {".git", ".venv", "artifacts", "data", "output"}
DENIED_ANYWHERE = {".git", ".venv", "__pycache__"}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def selected_files(repository: Path) -> list[Path]:
    selected: set[Path] = set()
    for relative in STATIC_FILES:
        path = repository / relative
        if not path.is_file():
            raise FileNotFoundError(f"required bundle member is missing: {relative}")
        selected.add(path)
    for relative in CODE_TREES:
        root = repository / relative
        if not root.is_dir():
            raise FileNotFoundError(f"required code tree is missing: {relative}")
        selected.update(root.rglob("*.py"))
    for path in selected:
        relative = path.relative_to(repository)
        if relative.parts[0] in DENIED_TOP_LEVEL or set(relative.parts) & DENIED_ANYWHERE:
            raise ValueError(f"denied path entered bundle: {relative.as_posix()}")
        if path.suffix.lower() in DENIED_SUFFIXES:
            raise ValueError(f"denied data/model suffix entered bundle: {relative.as_posix()}")
        lowered = path.name.lower()
        if lowered.startswith(".env") or "secret" in lowered or "credential" in lowered:
            raise ValueError(f"possible secret entered bundle: {relative.as_posix()}")
    return sorted(selected, key=lambda value: value.relative_to(repository).as_posix())


def tar_info(name: str, size: int, *, executable: bool = False) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mode = 0o755 if executable else 0o644
    return info


def build(repository: Path, output: Path) -> dict[str, object]:
    files = selected_files(repository)
    members: list[dict[str, object]] = []
    payloads: list[tuple[str, bytes, bool]] = []
    for path in files:
        relative = path.relative_to(repository).as_posix()
        payload = path.read_bytes()
        executable = path.suffix == ".sh" or path.name == "build_code_bundle.py"
        members.append({"path": relative, "bytes": len(payload), "sha256": sha256_bytes(payload)})
        payloads.append((relative, payload, executable))

    manifest = "".join(
        f"{member['sha256']}  {member['path']}\n" for member in members
    ).encode("utf-8")
    index = {
        "schema": "phase_ttc_runpod_code_bundle_v1",
        "bundle_name": BUNDLE_NAME,
        "code_only": True,
        "contains_data": False,
        "contains_models": False,
        "contains_credentials": False,
        "python": "3.11",
        "environment": "uv sync --frozen --no-dev",
        "runtime_lock": {"torch": "2.11.0+cu128", "torchvision": "0.26.0+cu128", "cuda": "12.8"},
        "members": members,
        "manifest_sha256": sha256_bytes(manifest),
    }
    index_payload = (json.dumps(index, indent=2, sort_keys=True) + "\n").encode("utf-8")

    output.parent.mkdir(parents=True, exist_ok=True)
    raw_tar = io.BytesIO()
    with tarfile.open(fileobj=raw_tar, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for relative, payload, executable in payloads:
            name = str(PurePosixPath(BUNDLE_NAME) / relative)
            archive.addfile(
                tar_info(name, len(payload), executable=executable), io.BytesIO(payload)
            )
        generated = (("MANIFEST.sha256", manifest), ("BUNDLE_INDEX.json", index_payload))
        for relative, payload in generated:
            name = str(PurePosixPath(BUNDLE_NAME) / relative)
            archive.addfile(tar_info(name, len(payload)), io.BytesIO(payload))
    with output.open("wb") as stream:
        with gzip.GzipFile(
            filename="", mode="wb", fileobj=stream, mtime=0, compresslevel=6
        ) as zipped:
            zipped.write(raw_tar.getvalue())
    archive_hash = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{archive_hash}  {output.name}\n", encoding="utf-8", newline="\n"
    )
    receipt = {
        "schema": "phase_ttc_runpod_code_build_receipt_v1",
        "archive_name": output.name,
        "archive_bytes": output.stat().st_size,
        "archive_sha256": archive_hash,
        "members": len(members),
        "payload_bytes": sum(int(member["bytes"]) for member in members),
        "member_manifest_sha256": sha256_bytes(manifest),
        "code_only": True,
        "contains_data_models_credentials_or_git": False,
    }
    output.with_suffix(output.suffix + ".receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return {"archive": str(output), **receipt}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/runpod_code/phase_ttc_runpod_pilot_code.tar.gz"),
    )
    args = parser.parse_args()
    repository = args.repository.resolve(strict=True)
    output = args.output if args.output.is_absolute() else repository / args.output
    print(json.dumps(build(repository, output), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
