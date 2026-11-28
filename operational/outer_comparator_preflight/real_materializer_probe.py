"""Run two public rows through the real rotating-cache row materializer on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Mapping, Set
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from .shard_audit import audit_probe_records


def canonical_sha256(value: object) -> str:
    """Hash a JSON-compatible value with a stable canonical serialization."""

    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    """Hash a file without loading it in memory."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_probe_rows(
    frame: pd.DataFrame, *, outer_sequences: Set[str]
) -> list[dict[str, Any]]:
    """Select one deterministic train row and one outer row from disjoint sequences."""

    ordered = frame.sort_values(
        ["sequence_id", "timestamp_us", "sample_token"], kind="mergesort"
    )
    sequence = ordered["sequence_id"].astype(str)
    train = ordered.loc[~sequence.isin(outer_sequences)].head(1)
    outer = ordered.loc[sequence.isin(outer_sequences)].head(1)
    if len(train) != 1 or len(outer) != 1:
        raise ValueError("Probe requires one train row and one outer row")
    return [*train.to_dict(orient="records"), *outer.to_dict(orient="records")]


def validate_probe_receipt(
    receipt: Mapping[str, Any], *, shard_sha256: str, shard_bytes: int
) -> bool:
    """Bind evidence to the exact real materializer entry point and shard bytes."""

    audit = receipt.get("audit")
    return bool(
        receipt.get("status") == "PASS"
        and receipt.get("entry_point")
        == "scripts.materialize_garlttc_rotating_cache._materialize_records"
        and receipt.get("shard_sha256") == shard_sha256
        and int(receipt.get("shard_bytes", -1)) == shard_bytes
        and receipt.get("precision_evaluated") is False
        and receipt.get("training_started") is False
        and receipt.get("gpu_used") is False
        and isinstance(audit, Mapping)
        and audit.get("status") == "PASS"
        and audit.get("train_sequences_disjoint_from_outer") is True
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eap-root", type=Path, required=True)
    parser.add_argument("--garlttc-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outer-fold", type=int, default=0)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {args.output_dir}")

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    design = protocol["outer_design"]
    outer_sequences = set(map(str, design[f"fold_{args.outer_fold}"]))
    all_sequences = {
        str(sequence)
        for fold in range(int(design["folds"]))
        for sequence in design[f"fold_{fold}"]
    }
    train_sequences = all_sequences - outer_sequences
    split = {
        "outer_fold": args.outer_fold,
        "train": sorted(train_sequences),
        "outer": sorted(outer_sequences),
    }

    from e_jepa_ttc.data.garlttc_eap import (
        load_garlttc_train_index,
        validate_garlttc_train_index,
    )
    from e_jepa_ttc.data.garlttc_lhr_cache import (
        GarlTTCLHRCacheConfig,
        _atomic_torch_save,
    )
    from scripts.materialize_garlttc_rotating_cache import _materialize_records

    index = load_garlttc_train_index(args.garlttc_root, sorted(all_sequences))
    validate_garlttc_train_index(index, expected_rows=88_744, allow_version_change=False)
    selected = select_probe_rows(index.merged, outer_sequences=outer_sequences)
    first_track = (
        index.merged.groupby(["sequence_id", "track_id"], dropna=False)["timestamp_us"]
        .min()
        .to_dict()
    )
    config = GarlTTCLHRCacheConfig(
        store_full_frame_events=False,
        store_garl_event_roi=True,
        store_jepa_event_roi=False,
        store_event_v4_common_roi=False,
        include_rgb=True,
        include_masks=False,
        workers=1,
        compression="gzip",
        compression_level=1,
    )
    config_payload = asdict(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shard = args.output_dir / "real-materializer-two-row.pt.gz"
    started = time.perf_counter()
    records, errors = _materialize_records(
        selected,
        eap_root=args.eap_root,
        config=config,
        first_track_lookup=first_track,
        workers=1,
    )
    wall_seconds = time.perf_counter() - started
    if errors or len(records) != 2:
        raise RuntimeError(
            f"Real materializer discarded rows: requested=2 materialized={len(records)} "
            f"errors={errors}"
        )
    audit = audit_probe_records(
        records,
        outer_sequences=outer_sequences,
        expected_train_rows=1,
        expected_outer_rows=1,
    )
    if audit["status"] != "PASS":
        raise RuntimeError(f"Probe exclusion audit failed: {audit}")
    _atomic_torch_save(records, shard, compression="gzip", compression_level=1)
    del records
    receipt = {
        "artifact_type": "phase_ttc_real_rotating_materializer_probe_v1",
        "status": "PASS",
        "entry_point": "scripts.materialize_garlttc_rotating_cache._materialize_records",
        "cpu_only": True,
        "workers": 1,
        "outer_fold": args.outer_fold,
        "protocol_sha256": file_sha256(args.protocol),
        "split_sha256": canonical_sha256(split),
        "config_sha256": canonical_sha256(config_payload),
        "config": config_payload,
        "source_data_sha256": index.data_sha256,
        "source_annotations_sha256": index.annotations_sha256,
        "source_rows_validated": index.source_merged_row_count,
        "shard_file": shard.name,
        "shard_bytes": shard.stat().st_size,
        "shard_sha256": file_sha256(shard),
        "wall_seconds": wall_seconds,
        "audit": audit,
        "targets_inspected": False,
        "precision_evaluated": False,
        "training_started": False,
        "gpu_used": False,
        "complete_rotation_key_verified": False,
        "rotation_key_guard_connected": False,
        "rotation_key_guard_note": (
            "validate_rotation_key is available for the future consumer, but this raw-media "
            "technical shard has no producer checkpoint and is not a reusable training cache."
        ),
    }
    (args.output_dir / "RECEIPT.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
