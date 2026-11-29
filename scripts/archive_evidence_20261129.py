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
    REPO.parent / "phase-ttc-detection-local/output/portable_experiments/pilot256_seed7_velocity_v1"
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
    # Post-recovery local follow-ups.  These roots are intentionally broad enough to retain
    # each trial's sealed predictions, checkpoints, configuration and final hash receipts while
    # remaining inside the derived-evidence boundary.  Missing roots are reported as optional so
    # the selection can be frozen before the independently run trials finish.
    "artifacts/dev32_outer/natural_concordance",
    "artifacts/dev32_outer/natural_concordance_fold0_256",
    "artifacts/dev32_outer/natural_concordance_fold1_256",
    "artifacts/dev32_outer/natural_concordance_fold2_256",
    "artifacts/dev32_outer/natural_concordance_fold3_256",
    "artifacts/dev32_outer/natural_concordance_fold4_256",
    "artifacts/dev32_outer/natural_concordance_fivefold_summary",
    "docs/sota_20261121/dev32_outer/natural_concordance",
    # The earlier panel226/ directory is a superseded pre-label attempt and is intentionally
    # excluded.  Only the producer-authorized blind seals are eligible.
    "artifacts/sota_20261121/event_detector_memory/panel226_blind",
    "artifacts/sota_20261121/event_detector_memory/panel264_blind",
    "docs/sota_20261121/event_detector_memory",
    "docs/sota_20261121/parallel_followup",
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

FOLLOWUP_REPO_SOURCES = (
    "artifacts/dev32_outer/natural_concordance_fold0_256",
    "artifacts/dev32_outer/natural_concordance_fold1_256",
    "artifacts/dev32_outer/natural_concordance_fold2_256",
    "artifacts/dev32_outer/natural_concordance_fold3_256",
    "artifacts/dev32_outer/natural_concordance_fold4_256",
    "artifacts/dev32_outer/natural_concordance_fivefold_summary",
    "docs/sota_20261121/dev32_outer/natural_concordance",
    "artifacts/sota_20261121/event_detector_memory/panel226_blind",
    "artifacts/sota_20261121/event_detector_memory/panel264_blind",
    "docs/sota_20261121/event_detector_memory",
    "docs/sota_20261121/parallel_followup",
    "docs/sota_20261121/storage/EVIDENCE_20261129_RECOVERY.md",
    "scripts/archive_evidence_20261129.py",
)

CAMPAIGN_REPO_SOURCES = (
    "docs/sota_20261121/parallel_followup/CARRY_GAPS.json",
    "docs/sota_20261121/parallel_followup/CARRY_GAPS.md",
    "docs/sota_20261121/event_proposal_saliency",
    "artifacts/sota_20261121/event_proposal_saliency/label_free_cache226/receipt.json",
    "artifacts/sota_20261121/event_proposal_saliency/label_free_cache264/receipt.json",
    "artifacts/sota_20261121/event_proposal_saliency/panel226_lineage_reproduction",
    "artifacts/sota_20261121/event_proposal_saliency/panel264_lineage_reproduction",
    "operational/event_proposal_saliency/__init__.py",
    "operational/event_proposal_saliency/cache.py",
    "operational/event_proposal_saliency/selection.py",
    "operational/event_proposal_saliency/run.py",
    "operational/event_proposal_saliency/compare.py",
    "tests/unit/test_event_proposal_saliency.py",
    "docs/sota_20261121/external_dsec_localization",
    "operational/external_dsec_localization/run.py",
    "operational/external_dsec_localization/dual_carry.py",
    "docs/sota_20261121/learned_box_refiner/PROTOCOL.md",
    "docs/sota_20261121/learned_box_refiner/REPORT.md",
    "docs/sota_20261121/learned_box_refiner/RESULTS_226.json",
    "docs/sota_20261121/learned_box_refiner/RESULTS_264.json",
    "docs/sota_20261121/learned_box_refiner/EXCLUSIONS.json",
    "operational/learned_box_refiner/__init__.py",
    "operational/learned_box_refiner/model.py",
    "operational/learned_box_refiner/run.py",
    "tests/test_learned_box_refiner.py",
    "artifacts/sota_20261121/learned_box_refiner/train_v4/model.pt",
    "artifacts/sota_20261121/learned_box_refiner/train_v4/training.json",
    "artifacts/sota_20261121/learned_box_refiner/panel226_blind_v4/predictions.json",
    "artifacts/sota_20261121/learned_box_refiner/panel226_blind_v4/seal.json",
    "artifacts/sota_20261121/learned_box_refiner/panel264_blind_v4/predictions.json",
    "artifacts/sota_20261121/learned_box_refiner/panel264_blind_v4/seal.json",
    "docs/sota_20261121/event_proposal_ssdlite",
    "artifacts/sota_20261121/event_proposal_ssdlite/panel226_blind_explicit_weights",
    "artifacts/sota_20261121/event_proposal_ssdlite/panel264_blind_explicit_weights",
    "artifacts/sota_20261121/event_proposal_ssdlite/ttc_replay226_blind",
    "artifacts/sota_20261121/event_proposal_ssdlite/ttc_replay264_blind",
    "operational/event_proposal_ssdlite",
    "tests/unit/test_event_proposal_ssdlite.py",
    "docs/sota_20261121/integrated_carry_concordance/RGB_BATCHED_TIMING_STATUS.md",
    "docs/sota_20261121/integrated_carry_concordance/RGB_BATCHED_TIMING_PROTOCOL.md",
    "operational/integrated_carry_concordance/rgb_batched_lower_bound.py",
    "docs/sota_20261121/storage/EVIDENCE_20261129_RECOVERY.md",
    "scripts/archive_evidence_20261129.py",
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
        ("external/detector_p0", path.relative_to(detector_p0), path) for path in found_detector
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


def repo_inventory(
    sources: tuple[str, ...] = REPO_SOURCES,
) -> tuple[list[tuple[str, Path, Path]], list[str]]:
    """Inventory only selected repository evidence for an offline incremental pass."""
    rows: list[tuple[str, Path, Path]] = []
    missing: list[str] = []
    for relative_text in sources:
        relative = Path(relative_text)
        found = files_under(REPO / relative)
        if not found:
            missing.append(f"repo/{relative.as_posix()}")
        rows.extend(("repo", path.relative_to(REPO), path) for path in found)
    unique = {(row[0], row[1].as_posix()): row for row in rows}
    return sorted(unique.values(), key=lambda row: row[1].as_posix()), missing


def archive_repo_snapshot(
    archive: Path,
    snapshot: str,
    sources: tuple[str, ...] = FOLLOWUP_REPO_SOURCES,
) -> Path:
    """Create a self-contained repository-only archive without external evidence roots."""
    manifests = archive / "manifests"
    manifest_path = manifests / f"EVIDENCE_{snapshot}.json"
    if manifest_path.exists() or manifest_path.with_suffix(".json.sha256").exists():
        raise FileExistsError(f"snapshot already exists; refusing overwrite: {manifest_path}")
    rows, missing = repo_inventory(sources)
    if missing:
        raise FileNotFoundError(f"required follow-up evidence is missing: {missing}")
    staging = archive / ".staging" / snapshot
    if staging.exists():
        raise FileExistsError(f"staging already exists; inspect it before retrying: {staging}")
    staging.mkdir(parents=True)
    append_journal(
        archive,
        {"event": "repo_snapshot_started", "snapshot": snapshot, "files": len(rows)},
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
            "source_roots": {"repo": "repository root (portable, resolve at restore time)"},
            "selection": (
                "self-contained 2026-11-29 local follow-up derived evidence; "
                "no raw datasets, media, source parquet or superseded panel226"
            ),
            "file_count": len(entries),
            "logical_bytes": sum(entry["bytes"] for entry in entries),
            "missing_optional_sources": [],
            "files": entries,
        }
        manifests.mkdir(parents=True, exist_ok=True)
        temporary_manifest = staging / manifest_path.name
        temporary_manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        manifest_digest = sha256(temporary_manifest)
        temporary_manifest.replace(manifest_path)
        manifest_path.with_suffix(".json.sha256").write_text(
            f"{manifest_digest}  {manifest_path.name}\n", encoding="ascii"
        )
        verified = verify_manifest(archive, manifest_path)
        append_journal(
            archive,
            {
                "event": "repo_snapshot_verified",
                "snapshot": snapshot,
                "manifest_sha256": manifest_digest,
                **verified,
            },
        )
        return manifest_path
    except Exception as error:
        append_journal(
            archive,
            {"event": "repo_snapshot_failed", "snapshot": snapshot, "error": repr(error)},
        )
        raise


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


def archive_repo_increment(
    archive: Path,
    base_manifest_path: Path,
    snapshot: str,
) -> Path:
    """Stage changed repository evidence over an immutable, remotely verified manifest.

    The base manifest's external entries and prior repository paths are retained. Only current
    selected repository paths are added or replaced. Objects already named by the base manifest
    are not recopied; the completed manifest must therefore be fully verified at its destination.
    """
    base_raw = base_manifest_path.read_bytes()
    base = json.loads(base_raw)
    if base.get("schema") != "phase_ttc_local_evidence_v1":
        raise ValueError("unsupported base evidence manifest schema")
    manifests = archive / "manifests"
    manifest_path = manifests / f"EVIDENCE_{snapshot}.json"
    if manifest_path.exists() or manifest_path.with_suffix(".json.sha256").exists():
        raise FileExistsError(f"snapshot already exists; refusing overwrite: {manifest_path}")
    staging = archive / ".staging" / snapshot
    if staging.exists():
        raise FileExistsError(f"staging already exists; inspect it before retrying: {staging}")
    staging.mkdir(parents=True)
    rows, missing = repo_inventory()
    entries = {
        (entry["source_root"], entry["source_relative_path"]): dict(entry)
        for entry in base["files"]
    }
    base_hashes = {entry["sha256"] for entry in base["files"]}
    copied = 0
    append_journal(
        archive,
        {
            "event": "repo_increment_started",
            "snapshot": snapshot,
            "base_manifest_sha256": hashlib.sha256(base_raw).hexdigest(),
            "repo_files": len(rows),
        },
    )
    try:
        for index, (source_id, relative, source_path) in enumerate(rows):
            before_size = source_path.stat().st_size
            digest = sha256(source_path)
            if source_path.stat().st_size != before_size:
                raise RuntimeError(f"source size changed while hashing: {source_path}")
            destination = object_path(archive, digest)
            if digest not in base_hashes and not destination.exists():
                temporary = staging / f"{index:06d}.{digest}.part"
                shutil.copyfile(source_path, temporary)
                if temporary.stat().st_size != before_size or sha256(temporary) != digest:
                    raise ValueError(f"staged copy differs from source: {source_path}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary.replace(destination)
                copied += 1
            elif destination.exists() and (
                destination.stat().st_size != before_size or sha256(destination) != digest
            ):
                raise ValueError(f"existing staged object does not match its digest: {destination}")
            entries[(source_id, relative.as_posix())] = {
                "source_root": source_id,
                "source_relative_path": relative.as_posix(),
                "bytes": before_size,
                "sha256": digest,
                "object_relative_path": object_path(archive, digest)
                .relative_to(archive)
                .as_posix(),
            }
        final_entries = sorted(
            entries.values(),
            key=lambda entry: (entry["source_root"], entry["source_relative_path"]),
        )
        payload = {
            **{key: value for key, value in base.items() if key != "files"},
            "snapshot": snapshot,
            "created_utc": datetime.now(UTC).isoformat(),
            "selection": (
                "immutable verified base plus current derived repository evidence; "
                "no raw datasets or media"
            ),
            "base_manifest": base_manifest_path.name,
            "base_manifest_sha256": hashlib.sha256(base_raw).hexdigest(),
            "file_count": len(final_entries),
            "logical_bytes": sum(entry["bytes"] for entry in final_entries),
            "missing_optional_sources": missing,
            "files": final_entries,
        }
        manifests.mkdir(parents=True, exist_ok=True)
        temporary_manifest = staging / manifest_path.name
        temporary_manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        manifest_digest = sha256(temporary_manifest)
        temporary_manifest.replace(manifest_path)
        manifest_path.with_suffix(".json.sha256").write_text(
            f"{manifest_digest}  {manifest_path.name}\n", encoding="ascii"
        )
        append_journal(
            archive,
            {
                "event": "repo_increment_staged",
                "snapshot": snapshot,
                "manifest_sha256": manifest_digest,
                "files": len(final_entries),
                "logical_bytes": payload["logical_bytes"],
                "new_objects_staged": copied,
                "destination_verification_required": True,
            },
        )
        return manifest_path
    except Exception as error:
        append_journal(
            archive,
            {"event": "repo_increment_failed", "snapshot": snapshot, "error": repr(error)},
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
    parser.add_argument(
        "command",
        choices=("archive", "repo-snapshot", "repo-increment", "verify", "restore"),
    )
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--external", type=Path, default=DEFAULT_EXTERNAL)
    parser.add_argument("--detector-p0", type=Path, default=DEFAULT_DETECTOR_P0)
    parser.add_argument("--event226-inputs", type=Path, default=DEFAULT_EVENT226_INPUTS)
    parser.add_argument("--event226-aug", type=Path, default=DEFAULT_EVENT226_AUG)
    parser.add_argument("--teacher-manifest", type=Path, default=DEFAULT_TEACHER_MANIFEST)
    parser.add_argument("--snapshot", default=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--base-manifest", type=Path)
    parser.add_argument("--repo-selection", choices=("followup", "campaign"), default="followup")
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
    elif args.command == "repo-snapshot":
        sources = (
            FOLLOWUP_REPO_SOURCES if args.repo_selection == "followup" else CAMPAIGN_REPO_SOURCES
        )
        print(archive_repo_snapshot(archive, args.snapshot, sources))
    elif args.command == "repo-increment":
        if args.base_manifest is None:
            raise ValueError("--base-manifest is required for repo-increment")
        print(archive_repo_increment(archive, args.base_manifest.resolve(), args.snapshot))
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
