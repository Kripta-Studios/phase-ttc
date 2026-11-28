from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from operational.outer_comparator_preflight.cache_reuse_audit import (
    RAW_EVENT_FIELDS,
    audit_teacher_manifest,
    build_event_fold_plan,
    select_fold_indices,
    summarize_event_fold_plan,
)
from operational.outer_comparator_preflight.outer_role_consumer import (
    EXPECTED_FREEZE_SCHEMA,
    EXPECTED_MODEL_REVISION,
    EXPECTED_WEIGHT_SHA256,
    train_indices,
    validate_frozen_teacher_lineage,
)
from operational.outer_comparator_preflight.preflight import (
    StorageCandidate,
    assess_preflight,
    choose_storage,
    inspect_mask_reader_call,
    inspect_official_layout,
    inspect_resource_roots,
    validate_rotation_key,
)
from operational.outer_comparator_preflight.r_a5_inner_epoch import compare_frozen_roles
from operational.outer_comparator_preflight.real_materializer_probe import (
    canonical_sha256,
    select_probe_rows,
    validate_probe_receipt,
)
from operational.outer_comparator_preflight.shard_audit import audit_probe_records

GIB = 1024**3


def test_storage_choice_uses_one_volume_and_prefers_rotating_when_retained_does_not_fit() -> None:
    candidates = [
        StorageCandidate("C", 30 * GIB, "C:"),
        StorageCandidate("D", 20 * GIB, "D:"),
    ]

    choice = choose_storage(
        candidates,
        retained_bytes=56 * GIB,
        rotating_peak_bytes=1 * GIB,
        reserve_bytes=10 * GIB,
    )

    assert choice == {
        "status": "READY_ROTATING",
        "mode": "rotating",
        "volume": "C:",
        "required_bytes": 1 * GIB,
        "free_bytes": 30 * GIB,
        "reserve_bytes": 10 * GIB,
    }


def test_storage_choice_never_combines_free_space_from_distinct_volumes() -> None:
    candidates = [
        StorageCandidate("first", 8 * GIB, "D:"),
        StorageCandidate("second", 8 * GIB, "E:"),
    ]

    choice = choose_storage(
        candidates,
        retained_bytes=12 * GIB,
        rotating_peak_bytes=12 * GIB,
        reserve_bytes=0,
    )

    assert choice["status"] == "BLOCKED_STORAGE"
    assert choice["mode"] is None
    assert choice["required_bytes"] == 12 * GIB


def test_resource_inventory_reports_names_without_leaking_configured_paths(
    tmp_path: Path,
) -> None:
    values = {
        "PRESENT_ROOT": str(tmp_path),
        "MISSING_ROOT": str(tmp_path / "not-there"),
    }

    result = inspect_resource_roots(
        ("PRESENT_ROOT", "MISSING_ROOT", "UNSET_ROOT"),
        environ=values,
    )

    assert result == [
        {"name": "PRESENT_ROOT", "configured": True, "exists": True},
        {"name": "MISSING_ROOT", "configured": True, "exists": False},
        {"name": "UNSET_ROOT", "configured": False, "exists": False},
    ]
    assert str(tmp_path) not in json.dumps(result)


def test_mask_reader_inspection_rejects_outdated_materializer_call(tmp_path: Path) -> None:
    script = tmp_path / "materialize.py"
    script.write_text("_materialize_row(row, config=config)\n", encoding="utf-8")

    result = inspect_mask_reader_call(script)

    assert result["status"] == "BLOCKED_API_MISMATCH"
    assert result["calls"] == 1
    assert result["calls_with_explicit_mask_reader"] == 0


def test_mask_reader_inspection_accepts_explicit_disabled_reader(tmp_path: Path) -> None:
    script = tmp_path / "materialize.py"
    script.write_text(
        "_materialize_row(row, config=config, mask_reader=mask_reader)\n",
        encoding="utf-8",
    )

    result = inspect_mask_reader_call(script)

    assert result["status"] == "READY"
    assert result["calls_with_explicit_mask_reader"] == 1


def test_official_layout_requires_parquets_checkout_and_all_protocol_sequences(
    tmp_path: Path,
) -> None:
    garl = tmp_path / "garl"
    eap = tmp_path / "eap"
    release = tmp_path / "release"
    for path in (
        garl / "data" / "train.parquet",
        garl / "annotations" / "train.parquet",
        release / "garl_ttc" / "__init__.py",
        release / "garl_ttc_benchmark" / "__init__.py",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    for sequence in ("a", "b"):
        sequence_dir = eap / "data" / "train" / sequence
        (sequence_dir / "rgb_shards").mkdir(parents=True)
        (sequence_dir / "events.h5").write_bytes(b"events")
        (sequence_dir / "rgb_shards" / "rgb-00000.tar").write_bytes(b"rgb")

    result = inspect_official_layout(
        garlttc_root=garl,
        eap_root=eap,
        release_root=release,
        protocol_sequences=("a", "b"),
    )

    assert result["status"] == "READY"
    assert result["protocol_sequences_present"] == 2
    assert "root" not in json.dumps(result).lower()


def test_shard_audit_proves_outer_exclusion_and_unique_identities() -> None:
    records = [
        {
            "sequence_id": "train-a",
            "sample_token": "train-token",
            "track_id": "train-track",
            "public_track_id": "train-public",
            "timestamp_us": 1,
        },
        {
            "sequence_id": "outer-a",
            "sample_token": "outer-token",
            "track_id": "outer-track",
            "public_track_id": "outer-public",
            "timestamp_us": 2,
        },
    ]

    result = audit_probe_records(
        records,
        outer_sequences={"outer-a"},
        expected_train_rows=1,
        expected_outer_rows=1,
    )

    assert result["status"] == "PASS"
    assert result["train_sequences_disjoint_from_outer"] is True
    assert result["identity_count"] == result["unique_identity_count"] == 2
    assert "sample_token" not in json.dumps(result)


def test_assessment_blocks_preparation_without_reading_labels_or_media() -> None:
    payload = assess_preflight(
        resources=[{"name": "DATA", "configured": False, "exists": False}],
        storage={"status": "READY_ROTATING", "mode": "rotating"},
        materializer={"status": "BLOCKED_API_MISMATCH"},
    )

    assert payload["status"] == "PREPARATION_BLOCKED"
    assert payload["labels_read"] is False
    assert payload["media_read"] is False
    assert payload["training_started"] is False
    assert payload["blockers"] == [
        "resource_missing:DATA",
        "materializer:BLOCKED_API_MISMATCH",
    ]


def test_assessment_never_claims_training_readiness_from_disk_preflight() -> None:
    payload = assess_preflight(
        resources=[{"name": "DATA", "configured": True, "exists": True}],
        storage={"status": "READY_ROTATING", "mode": "rotating"},
        materializer={"status": "READY"},
    )

    assert payload["status"] == "TECHNICAL_SHARD_ADMISSIBLE"
    assert payload["training_ready"] is False
    assert payload["rotation_consumer_verified"] is False


def test_rotation_key_requires_config_split_and_protocol_hashes() -> None:
    complete = {
        "protocol_sha256": "a" * 64,
        "outer_fold": 0,
        "inner_fold_or_refit": "inner0",
        "seed": 7,
        "producer_weight_sha256": "b" * 64,
        "modality": "visual_only",
        "history_budget_ms": 600,
        "config_sha256": "c" * 64,
        "split_sha256": "d" * 64,
    }

    result = validate_rotation_key(complete)

    assert result["status"] == "READY"
    assert len(result["cache_key_sha256"]) == 64
    with pytest.raises(ValueError, match="split_sha256"):
        validate_rotation_key(
            {key: value for key, value in complete.items() if key != "split_sha256"}
        )


def test_real_materializer_probe_selects_disjoint_train_and_outer_rows() -> None:
    import pandas as pd

    frame = pd.DataFrame.from_records(
        [
            {"sequence_id": "outer-a", "sample_token": "o", "timestamp_us": 2},
            {"sequence_id": "train-a", "sample_token": "t", "timestamp_us": 1},
            {"sequence_id": "train-b", "sample_token": "u", "timestamp_us": 3},
        ]
    )

    selected = select_probe_rows(frame, outer_sequences={"outer-a"})

    assert [row["sequence_id"] for row in selected] == ["train-a", "outer-a"]
    assert canonical_sha256({"outer": ["outer-a"], "train": ["train-a"]}) == (
        "b23866b626eede696242d7f83866d85a3ec31b19f2e69723e26a3f64c6b8ce3d"
    )


def test_real_materializer_receipt_requires_exact_entry_point_and_shard_hash() -> None:
    receipt = {
        "status": "PASS",
        "entry_point": "scripts.materialize_garlttc_rotating_cache._materialize_records",
        "shard_sha256": "e" * 64,
        "shard_bytes": 123,
        "precision_evaluated": False,
        "training_started": False,
        "gpu_used": False,
        "audit": {"status": "PASS", "train_sequences_disjoint_from_outer": True},
    }

    assert validate_probe_receipt(receipt, shard_sha256="e" * 64, shard_bytes=123)
    receipt["entry_point"] = "operational.matched_outer.io_probe.materialize_records_current"
    assert not validate_probe_receipt(receipt, shard_sha256="e" * 64, shard_bytes=123)


def test_event_cache_fold_plan_excludes_outer_before_npz_access() -> None:
    manifests = [
        {
            "name": "shard_00000.npz",
            "rows": 2,
            "ordinals": [0, 1],
            "status": "VERIFIED",
            "raw_sha256": {"train-a": "a" * 64},
            "sha256": "b" * 64,
        },
        {
            "name": "shard_00001.npz",
            "rows": 1,
            "ordinals": [2],
            "status": "VERIFIED",
            "raw_sha256": {"outer-a": "c" * 64},
            "sha256": "d" * 64,
        },
    ]

    plan = build_event_fold_plan(manifests, outer_sequences={"outer-a"})

    assert plan["train_shards"] == ["shard_00000.npz"]
    assert plan["outer_shards"] == ["shard_00001.npz"]
    assert plan["train_rows"] == 2
    assert plan["outer_rows"] == 1
    assert "target_ttc" not in RAW_EVENT_FIELDS


def test_event_cache_fold_plan_marks_mixed_shard_for_row_level_filtering() -> None:
    mixed = [
        {
            "name": "shard_00000.npz",
            "rows": 2,
            "ordinals": [0, 1],
            "status": "VERIFIED",
            "raw_sha256": {"train-a": "a" * 64, "outer-a": "b" * 64},
            "sha256": "c" * 64,
        }
    ]

    plan = build_event_fold_plan(mixed, outer_sequences={"outer-a"})

    assert plan["mixed_shards"] == ["shard_00000.npz"]
    assert select_fold_indices(
        np.asarray(["train-a_0", "outer-a_0", "train-b_0"]),
        outer_sequences={"outer-a"},
    ) == ([0, 2], [1])

    summary = summarize_event_fold_plan(plan)
    assert summary["row_level_filter_required"] is True
    assert summary["mixed_shards"] == ["shard_00000.npz"]
    assert "train_shards" not in summary


def test_teacher_audit_never_promotes_full_source_to_outer_role(tmp_path: Path) -> None:
    manifest = tmp_path / "TEACHER_MANIFEST.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "COMPLETE_VERIFIED",
                "row_count": 88_744,
                "sequence_count": 40,
                "ordered_shards": [{}] * 2_774,
                "teacher_weights_sha256": "a" * 64,
                "optimizer_updates": 0,
            }
        ),
        encoding="utf-8",
    )

    audit = audit_teacher_manifest(manifest)

    assert audit["status"] == "SOURCE_ONLY_NO_OUTER_ROLE_BINDING"
    assert audit["outer_role_loader_available"] is False
    assert audit["teacher_target_values_read"] is False


def test_outer_role_lineage_requires_frozen_zero_update_teacher() -> None:
    manifest = {
        "status": "COMPLETE_VERIFIED",
        "kind": "TEACHER",
        "row_count": 88_744,
        "sequence_count": 40,
        "teacher_weights_sha256": EXPECTED_WEIGHT_SHA256,
        "optimizer_updates": 0,
    }
    freeze = {
        "schema": EXPECTED_FREEZE_SCHEMA,
        "model_revision": EXPECTED_MODEL_REVISION,
        "ordered_tensor_weights_sha256": EXPECTED_WEIGHT_SHA256,
        "optimizer_updates": 0,
        "TTC_targets_read_by_teacher": False,
    }
    admission = {
        "status": "PASSED",
        "complete_rows": 88_744,
        "optimizer_updates": 0,
        "TTC_targets_read": False,
        "ordered_teacher_weights_sha256": EXPECTED_WEIGHT_SHA256,
    }

    result = validate_frozen_teacher_lineage(manifest, freeze, admission)

    assert result["optimizer_updates_on_train40"] == 0
    bad = dict(freeze, optimizer_updates=1)
    with pytest.raises(ValueError, match="lineage"):
        validate_frozen_teacher_lineage(manifest, bad, admission)


def test_outer_role_indices_filter_mixed_shard_before_array_use() -> None:
    tokens = np.asarray(["train-a_1", "outer-a_2", "train-b_3"])

    assert train_indices(tokens, {"outer-a"}) == [0, 2]


def test_rgb_roles_must_exactly_match_nested_split() -> None:
    import pandas as pd

    protocol = {
        "outer_design": {
            "folds": 3,
            "fold_0": ["v"],
            "fold_1": ["h"],
            "fold_2": ["p"],
        }
    }
    rows = pd.DataFrame(
        {"sequence_id": ["p", "h", "v"], "role": ["P", "H", "V"]}
    )

    result = compare_frozen_roles(
        rows, protocol, outer_fold=0, inner_validation_fold=1
    )

    assert result["status"] == "EXACT_MATCH"
