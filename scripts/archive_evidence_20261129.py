"""Incrementally archive the 2026-11-29 campaign's irreplaceable derived evidence.

The archive is a content-addressed local object store. New objects are copied through staging,
hashed before publication and read back after publication. Sources are never changed or removed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = Path("E:/PHASE_TTC_EVIDENCE_20261129")
DEFAULT_EXTERNAL = Path("E:/PHASE_TTC_ROBUST_SCALE_TRAINING")
DEFAULT_EVENT226_INPUTS = Path("E:/PHASE_TTC_EVENT226/remote_package_final")
DEFAULT_EVENT226_AUG = Path("E:/PHASE_TTC_EVENT226_TEMPORAL_AUG")
DEFAULT_TEACHER_MANIFEST = (
    REPO.parent / "e-jepa-ttc-v13-rgb-port/artifacts/rgb_port_20261008/P_DINO_MANIFEST.json"
)
DEFAULT_DETECTOR_P0 = (
    REPO.parent
    / "phase-ttc-detection-local/output/portable_experiments/pilot256_seed7_velocity_v1"
)

# Deliberately narrow: derived predictions, OOF tensors, gates/checkpoints, detector outputs and
# temporal signals. No dataset, HDF5, media, parquet source or cache root is eligible.
REPO_SOURCES = (
    "artifacts/sota_20261121/robust_scale_training",
    "artifacts/sota_20261121/invariant_box",
    "artifacts/sota_20261121/routing_transfer",
    "artifacts/sota_20261121/quality_routing",
    "artifacts/sota_20261121/scale_consistency",
    "artifacts/sota_20261121/track_readout",
    "artifacts/sota_20261121/detector",
    "artifacts/sota_20261121/test_candidate",
    "artifacts/sota_20261121/event_detector226",
    "docs/sota_20261121/event_detector226",
    "artifacts/sota_20261121/coverage226",
    "artifacts/sota_20261121/latency_winner",
    # Corrected latency20 s7 evidence only; fp32.json is a discarded buggy run.
    "artifacts/latency20/bf16.json",
    "artifacts/latency20/bf16_320x192.json",
    "artifacts/sota_20261121/event_detector_aug",
    "operational/compact_rgb_outer/run/inputs",
    "operational/compact_rgb_outer/run/models",
    "docs/sota_20261121/compact_rgb_outer",
    "docs/sota_20261121/event_detector_aug",
    "artifacts/sota_20261121/roi_temporal_ablation",
    "docs/sota_20261121/roi_temporal_ablation",
    "docs/sota_20261121/hybrid_latency",
    "artifacts/dev32_teacher/r_a5_exact",
    "artifacts/dev32_teacher/outer0_inner2_P",
    "artifacts/dev32_teacher/receipt_history",
    "docs/sota_20261121/dev32_teacher",
    "docs/sota_20261121/storage/EVIDENCE_20261129_RUNPOD_COMPACT.json",
    "docs/sota_20261121/storage/EVIDENCE_20261129_RUNPOD.json",
    "docs/sota_20261121/storage/EVIDENCE_20261129_RECOVERY.md",
    "docs/sota_20261121/CAMPANA_EXTERIOR_20261129.md",
    "artifacts/dev32_outer/complete_components_fold0_real32_v3",
    "artifacts/dev32_outer/real_outer0_inner2_2",
    "artifacts/dev32_outer/pilot_outer0_inner2_real32",
    "artifacts/dev32_outer/reduced_fold0_real32",
    "artifacts/dev32_outer/stratified_history_panel_768",
    "artifacts/dev32_outer/t3_history_panel_768",
    "artifacts/dev32_outer/mixed_clean_fold0_256",
    "artifacts/dev32_outer/mixed_clean_fold1_256",
    "artifacts/dev32_outer/mixed_clean_fold2_256",
    "artifacts/dev32_outer/mixed_clean_fold3_256",
    "artifacts/dev32_outer/mixed_clean_fold4_256",
    "artifacts/dev32_outer/mixed_clean_fivefold_summary",
    "docs/sota_20261121/dev32_outer",
    "artifacts/rgb_scale_matching_20261129",
    "docs/sota_20261121/rgb_scale_matching",
    "operational/clean_ttc_boost/models",
    "operational/clean_ttc_boost/run/OOF_PREDICTIONS.npz",
    "operational/coda_transfer/run/PREDICTIONS_SEALED.csv",
    "operational/coda_transfer/run/SEAL.json",
    "operational/coda_transfer/replication/PREDICTIONS_SEALED.csv",
    "operational/coda_transfer/replication/SEAL.json",
    "docs/sota_20261121/agreement_blend/PREDICTIONS.npz",
    "docs/sota_20261121/agreement_blend/s7/PREDICTIONS.npz",
    "docs/sota_20261121/agreement_blend/s7/geometry_phase/PREDICTIONS.npz",
    "docs/sota_20261121/boost_rgb_blend/PREDICTIONS.npz",
    "docs/sota_20261121/boost_rgb_blend/PREDICTIONS_TTC_SPACE_DISCARDED.npz",
    "docs/sota_20261121/scale_consistency/PREDICTIONS.npz",
    "docs/sota_20261121/routing_transfer/PREDICTIONS_SCORED.csv",
    "docs/sota_20261121/detector_calibration/run/MODELS.json",
    "docs/sota_20261121/detector_calibration/run/PREDICTIONS.json",
    "docs/sota_20261121/detector_calibration/run/PREDICTIONS_SEAL.json",
    "docs/sota_20261121/detector_calibration/temporal_followup/run/PREDICTIONS.json",
    "docs/sota_20261121/detector_calibration/temporal_followup/run/PREDICTIONS_SEAL.json",
    "docs/sota_20261121/event_detector226/vector_tracker/PARITY_TRAINED.json",
    "docs/sota_20261121/coverage226/COMPLEMENTARITY.json",
    "docs/sota_20261121/coverage226/COMPLEMENTARITY.SHA256.json",
    # Derived scored CODa receipt requested for local recovery; never committed to Git.
    "artifacts/dataset/coda_transfer/replication/SCORED_ROWS.csv",
    "docs/sota_20261121/coda_transfer/RUN_RECEIPT.json",
    "docs/sota_20261121/coda_transfer/replication/RUN_RECEIPT.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_under(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return []


def inventory(
    external: Path,
    detector_p0: Path,
    event226_inputs: Path,
    event226_aug: Path,
    teacher_manifest: Path,
) -> tuple[list[tuple[str, Path, Path]], list[str]]:
    """Return ``(source_id, relative_path, absolute_path)`` and absent optional sources."""
    rows: list[tuple[str, Path, Path]] = []
    missing: list[str] = []
    for relative_text in REPO_SOURCES:
        relative = Path(relative_text)
        found = files_under(REPO / relative)
        if not found:
            missing.append(f"repo/{relative.as_posix()}")
        rows.extend(("repo", path.relative_to(REPO), path) for path in found)
    found_external = files_under(external)
    if not found_external:
        raise FileNotFoundError(f"missing required external evidence root: {external}")
    rows.extend(
        ("external/robust_scale_training", path.relative_to(external), path)
        for path in found_external
    )
    found_detector = files_under(detector_p0)
    if not found_detector:
        raise FileNotFoundError(f"missing required detector P0 evidence root: {detector_p0}")
    rows.extend(
        ("external/detector_p0", path.relative_to(detector_p0), path)
        for path in found_detector
    )
    found_event226 = files_under(event226_inputs)
    if not found_event226:
        raise FileNotFoundError(f"missing required event226 inputs: {event226_inputs}")
    rows.extend(
        ("external/event226_inputs", path.relative_to(event226_inputs), path)
        for path in found_event226
    )
    found_event226_aug = files_under(event226_aug)
    if not found_event226_aug:
        raise FileNotFoundError(f"missing required event226 augmentation cache: {event226_aug}")
    rows.extend(
        ("external/event226_aug", path.relative_to(event226_aug), path)
        for path in found_event226_aug
    )
    if not teacher_manifest.is_file():
        raise FileNotFoundError(f"missing required teacher manifest: {teacher_manifest}")
    rows.append(("external/teacher_manifest", Path(teacher_manifest.name), teacher_manifest))
    unique: dict[tuple[str, str], tuple[str, Path, Path]] = {}
    for row in rows:
        identity = (row[0], row[1].as_posix())
        previous = unique.get(identity)
        if previous is not None and previous[2].resolve() != row[2].resolve():
            raise ValueError(f"conflicting source identity in evidence inventory: {identity}")
        unique[identity] = row
    return sorted(unique.values(), key=lambda row: (row[0], row[1].as_posix())), missing


def object_path(archive: Path, digest: str) -> Path:
    return archive / "objects" / digest[:2] / digest


def append_journal(archive: Path, payload: dict[str, Any]) -> None:
    archive.mkdir(parents=True, exist_ok=True)
    with (archive / "JOURNAL.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def verify_manifest(archive: Path, manifest_path: Path) -> dict[str, int]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    total = 0
    for entry in payload["files"]:
        path = object_path(archive, entry["sha256"])
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"missing or wrong-size archive object: {path}")
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"read-back hash mismatch: {path}")
        total += entry["bytes"]
    if total != payload["logical_bytes"] or len(payload["files"]) != payload["file_count"]:
        raise ValueError("manifest totals do not match its entries")
    return {"files": len(payload["files"]), "logical_bytes": total}


def archive_snapshot(
    archive: Path,
    external: Path,
    detector_p0: Path,
    event226_inputs: Path,
    event226_aug: Path,
    teacher_manifest: Path,
    snapshot: str,
) -> Path:
    manifests = archive / "manifests"
    manifest_path = manifests / f"EVIDENCE_{snapshot}.json"
    if manifest_path.exists() or manifest_path.with_suffix(".json.sha256").exists():
        raise FileExistsError(f"snapshot already exists; refusing overwrite: {manifest_path}")
    rows, missing = inventory(
        external.resolve(),
        detector_p0.resolve(),
        event226_inputs.resolve(),
        event226_aug.resolve(),
        teacher_manifest.resolve(),
    )
    staging = archive / ".staging" / snapshot
    if staging.exists():
        raise FileExistsError(f"staging already exists; inspect it before retrying: {staging}")
    staging.mkdir(parents=True)
    append_journal(
        archive,
        {"event": "snapshot_started", "snapshot": snapshot, "files": len(rows)},
    )
    entries: list[dict[str, Any]] = []
    try:
        for index, (source_id, relative, source_path) in enumerate(rows):
            before_size = source_path.stat().st_size
            digest = sha256(source_path)
            if source_path.stat().st_size != before_size:
                raise RuntimeError(f"source size changed while hashing: {source_path}")
            destination = object_path(archive, digest)
            if destination.exists():
                if destination.stat().st_size != before_size or sha256(destination) != digest:
                    raise ValueError(f"existing object does not match its digest: {destination}")
            else:
                temporary = staging / f"{index:06d}.{digest}.part"
                shutil.copyfile(source_path, temporary)
                if temporary.stat().st_size != before_size or sha256(temporary) != digest:
                    raise ValueError(f"staged copy differs from source: {source_path}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary.replace(destination)
            entries.append(
                {
                    "source_root": source_id,
                    "source_relative_path": relative.as_posix(),
                    "bytes": before_size,
                    "sha256": digest,
                    "object_relative_path": destination.relative_to(archive).as_posix(),
                }
            )
        payload = {
            "schema": "phase_ttc_local_evidence_v1",
            "snapshot": snapshot,
            "created_utc": datetime.now(UTC).isoformat(),
            "source_roots": {
                "repo": "repository root (portable, resolve at restore time)",
                "external/robust_scale_training": (
                    "external/robust_scale_training (archived from explicitly supplied root)"
                ),
                "external/detector_p0": (
                    "external/detector_p0 (archived from explicitly supplied sibling root)"
                ),
                "external/event226_inputs": (
                    "external/event226_inputs (frozen derived train/panel cache package)"
                ),
                "external/event226_aug": (
                    "external/event226_aug (derived temporal augmentation signals)"
                ),
                "external/teacher_manifest": (
                    "external/teacher_manifest (historical authority only; no regional shards)"
                ),
            },
            "selection": "derived evidence only; no raw datasets or media",
            "file_count": len(entries),
            "logical_bytes": sum(entry["bytes"] for entry in entries),
            "missing_optional_sources": missing,
            "files": entries,
        }
        manifests.mkdir(parents=True, exist_ok=True)
        temporary_manifest = staging / manifest_path.name
        temporary_manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        manifest_digest = sha256(temporary_manifest)
        temporary_manifest.replace(manifest_path)
        sidecar = manifest_path.with_suffix(".json.sha256")
        sidecar.write_text(f"{manifest_digest}  {manifest_path.name}\n", encoding="ascii")
        verified = verify_manifest(archive, manifest_path)
        if sha256(manifest_path) != manifest_digest:
            raise ValueError("manifest changed during read-back verification")
        append_journal(
            archive,
            {
                "event": "snapshot_verified",
                "snapshot": snapshot,
                "manifest": manifest_path.relative_to(archive).as_posix(),
                "manifest_sha256": manifest_digest,
                **verified,
            },
        )
        return manifest_path
    except Exception as error:
        append_journal(
            archive,
            {"event": "snapshot_failed", "snapshot": snapshot, "error": repr(error)},
        )
        raise


def restore(archive: Path, manifest_path: Path, destination: Path) -> None:
    """Restore into a new directory; existing destinations are never merged or overwritten."""
    if destination.exists():
        raise FileExistsError(f"restore destination exists; refusing merge: {destination}")
    verify_manifest(archive, manifest_path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    destination.mkdir(parents=True)
    for entry in payload["files"]:
        target = destination / entry["source_root"] / entry["source_relative_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(object_path(archive, entry["sha256"]), target)
        if target.stat().st_size != entry["bytes"] or sha256(target) != entry["sha256"]:
            raise ValueError(f"restored file failed verification: {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("archive", "verify", "restore"))
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--external", type=Path, default=DEFAULT_EXTERNAL)
    parser.add_argument("--detector-p0", type=Path, default=DEFAULT_DETECTOR_P0)
    parser.add_argument("--event226-inputs", type=Path, default=DEFAULT_EVENT226_INPUTS)
    parser.add_argument("--event226-aug", type=Path, default=DEFAULT_EVENT226_AUG)
    parser.add_argument("--teacher-manifest", type=Path, default=DEFAULT_TEACHER_MANIFEST)
    parser.add_argument("--snapshot", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    archive = args.archive.resolve()
    if args.command == "archive":
        path = archive_snapshot(
            archive,
            args.external,
            args.detector_p0,
            args.event226_inputs,
            args.event226_aug,
            args.teacher_manifest,
            args.snapshot,
        )
        print(path)
    elif args.command == "verify":
        if args.manifest is None:
            raise ValueError("--manifest is required for verify")
        print(json.dumps(verify_manifest(archive, args.manifest.resolve()), indent=2))
    else:
        if args.manifest is None or args.destination is None:
            raise ValueError("--manifest and --destination are required for restore")
        restore(archive, args.manifest.resolve(), args.destination.resolve())
        print(args.destination.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
