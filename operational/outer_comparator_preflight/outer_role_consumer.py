"""Build and probe a configurable outer-fold event/teacher consumer."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

EXPECTED_FREEZE_SCHEMA = "train40_frozen_original_dino_teacher_v1"
EXPECTED_MODEL_REVISION = "e959efa74c867491dcfe3ec3e4f97382e39025b3"
EXPECTED_WEIGHT_SHA256 = "96ad081d5863ba14707d2e3bb734b7fa8dfbf3248cb67ddfcc74d86dd160d628"
EVENT_FIELDS = (
    "ordinals",
    "events",
    "tokens",
    "visible_heights",
    "boxes",
    "square",
    "motion",
    "delta",
)


def file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 digest."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    """Hash a JSON-compatible value canonically."""

    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def sequence_from_token(token: str) -> str:
    """Extract the public sequence key from a TRAIN40 row key."""

    return token.split("_", 1)[0]


def train_indices(tokens: np.ndarray, outer_sequences: set[str]) -> list[int]:
    """Resolve the whitelist before any observation or teacher array is read."""

    return [
        index
        for index, token in enumerate(tokens.astype(str).tolist())
        if sequence_from_token(token) not in outer_sequences
    ]


def validate_frozen_teacher_lineage(
    manifest: Mapping[str, Any],
    freeze: Mapping[str, Any],
    admission: Mapping[str, Any],
) -> dict[str, Any]:
    """Admit only the pinned zero-update external DINO extractor lineage."""

    if (
        manifest.get("status") != "COMPLETE_VERIFIED"
        or manifest.get("kind") != "TEACHER"
        or manifest.get("row_count") != 88_744
        or manifest.get("sequence_count") != 40
        or manifest.get("teacher_weights_sha256") != EXPECTED_WEIGHT_SHA256
        or manifest.get("optimizer_updates") != 0
        or freeze.get("schema") != EXPECTED_FREEZE_SCHEMA
        or freeze.get("model_revision") != EXPECTED_MODEL_REVISION
        or freeze.get("ordered_tensor_weights_sha256") != EXPECTED_WEIGHT_SHA256
        or freeze.get("optimizer_updates") != 0
        or freeze.get("TTC_targets_read_by_teacher") is not False
        or admission.get("status") != "PASSED"
        or admission.get("complete_rows") != 88_744
        or admission.get("optimizer_updates") != 0
        or admission.get("TTC_targets_read") is not False
        or admission.get("ordered_teacher_weights_sha256") != EXPECTED_WEIGHT_SHA256
    ):
        raise ValueError("Frozen external teacher lineage differs")
    return {
        "kind": "frozen_external_dinov3_relational_extractor",
        "repository": "facebook/dinov3-convnext-large-pretrain-lvd1689m",
        "revision": EXPECTED_MODEL_REVISION,
        "ordered_weights_sha256": EXPECTED_WEIGHT_SHA256,
        "optimizer_updates_on_train40": 0,
        "ttc_targets_read": False,
    }


def build_outer_role_receipt(
    *,
    event_root: Path,
    teacher_source_root: Path,
    protocol_path: Path,
    config_path: Path,
    outer_fold: int,
    seed: int,
) -> dict[str, Any]:
    """Verify exact row-key parity and bind a train-only role to a real split."""

    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    outer_sequences = set(map(str, protocol["outer_design"][f"fold_{outer_fold}"]))
    manifest_path = teacher_source_root / "TEACHER_MANIFEST.json"
    freeze_path = teacher_source_root / "TEACHER_FREEZE.json"
    admission_path = teacher_source_root / "TEACHER_COMPLETE_ADMISSION.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    lineage = validate_frozen_teacher_lineage(
        manifest,
        json.loads(freeze_path.read_text(encoding="utf-8")),
        json.loads(admission_path.read_text(encoding="utf-8")),
    )
    teacher_root = teacher_source_root / "teacher"
    ordered_train_keys: list[str] = []
    outer_rows = 0
    mixed_shards: list[str] = []
    event_receipts = sorted(event_root.glob("shard_*.json"))
    if len(event_receipts) != len(manifest["ordered_shards"]):
        raise ValueError("Event/teacher shard inventories differ")
    for event_receipt, teacher_ref in zip(
        event_receipts, manifest["ordered_shards"], strict=True
    ):
        name = event_receipt.with_suffix(".npz").name
        if name != teacher_ref["name"]:
            raise ValueError("Event/teacher shard ordering differs")
        event_path = event_root / name
        teacher_path = teacher_root / name
        with np.load(event_path, allow_pickle=False) as event_store:
            event_tokens = event_store["tokens"].astype(str)
        with np.load(teacher_path, allow_pickle=False) as teacher_store:
            teacher_tokens = teacher_store["tokens"].astype(str)
        if not np.array_equal(event_tokens, teacher_tokens):
            raise ValueError(f"Event/teacher row keys differ: {name}")
        selected = train_indices(event_tokens, outer_sequences)
        outer_rows += len(event_tokens) - len(selected)
        if selected and len(selected) != len(event_tokens):
            mixed_shards.append(name)
        ordered_train_keys.extend(event_tokens[selected].tolist())
    if len(ordered_train_keys) + outer_rows != 88_744:
        raise ValueError("Outer role does not cover TRAIN40 exactly")
    identity = {
        "protocol_sha256": file_sha256(protocol_path),
        "config_sha256": file_sha256(config_path),
        "outer_fold": outer_fold,
        "seed": seed,
        "teacher_weights_sha256": EXPECTED_WEIGHT_SHA256,
        "consumer": "E_A5_event_auxiliary_dinov3_relational",
    }
    return {
        "schema": "phase_ttc_outer_event_teacher_role_v1",
        "status": "PASS_EXACT_OUTER_ROLE_FILTER",
        "consumer": "E_A5_event_auxiliary_dinov3_relational",
        "not_a_claim_for": ["R_A5_RGB", "PHASE_RGB_BOX", "outer_accuracy"],
        "outer_fold": outer_fold,
        "seed": seed,
        "protocol_sha256": identity["protocol_sha256"],
        "config_sha256": identity["config_sha256"],
        "role_key_sha256": canonical_sha256(identity),
        "teacher_manifest_sha256": file_sha256(manifest_path),
        "teacher_freeze_sha256": file_sha256(freeze_path),
        "teacher_admission_sha256": file_sha256(admission_path),
        "lineage": lineage,
        "train_rows": len(ordered_train_keys),
        "outer_rows_excluded": outer_rows,
        "outer_sequences": sorted(outer_sequences),
        "ordered_train_row_key_sha256": canonical_sha256(ordered_train_keys),
        "train_row_key_set_sha256": canonical_sha256(sorted(ordered_train_keys)),
        "mixed_shards": mixed_shards,
        "filter_order": "tokens_then_train_indices_then_observations_and_teacher_targets",
        "target_ttc_values_read": False,
        "teacher_targets_are_label_free": True,
        "epoch_data_consumer_ready": True,
        "training_ready": False,
    }


def probe_outer_role(
    *,
    receipt: Mapping[str, Any],
    event_root: Path,
    teacher_source_root: Path,
    max_rows: int,
) -> dict[str, Any]:
    """Read a bounded real CPU batch through the exact filtered consumer path."""

    if receipt.get("status") != "PASS_EXACT_OUTER_ROLE_FILTER" or max_rows <= 0:
        raise ValueError("Outer role receipt or row bound differs")
    outer_sequences = set(map(str, receipt["outer_sequences"]))
    teacher_root = teacher_source_root / "teacher"
    chosen = list(map(str, receipt["mixed_shards"]))
    if not chosen:
        chosen = [path.name for path in sorted(event_root.glob("shard_*.npz"))]
    observed_tokens: list[str] = []
    event_shapes: dict[str, list[int]] = {}
    teacher_shapes: dict[str, list[int]] = {}
    for name in chosen:
        event_path = event_root / name
        teacher_path = teacher_root / name
        with np.load(event_path, allow_pickle=False) as event_store:
            tokens = event_store["tokens"].astype(str)
            selected = train_indices(tokens, outer_sequences)
            selected = selected[: max_rows - len(observed_tokens)]
            if not selected:
                continue
            selected_tokens = tokens[selected].tolist()
            # The whitelist is resolved before these observation arrays are touched.
            event_shapes = {
                field: list(event_store[field][selected].shape) for field in EVENT_FIELDS
            }
        with np.load(teacher_path, allow_pickle=False) as teacher_store:
            teacher_tokens = teacher_store["tokens"].astype(str)
            if teacher_tokens[selected].tolist() != selected_tokens:
                raise ValueError("Filtered event/teacher keys differ")
            teacher_shapes = {
                field: list(teacher_store[field][selected].shape)
                for field in ("relation_targets", "relation_valid")
            }
        observed_tokens.extend(selected_tokens)
        if len(observed_tokens) == max_rows:
            break
    if len(observed_tokens) != max_rows or any(
        sequence_from_token(token) in outer_sequences for token in observed_tokens
    ):
        raise ValueError("Bounded consumer probe did not remain train-only")
    return {
        "status": "PASS_BOUNDED_REAL_CPU_CONSUMER",
        "rows": len(observed_tokens),
        "row_keys_sha256": canonical_sha256(observed_tokens),
        "event_shapes": event_shapes,
        "teacher_shapes": teacher_shapes,
        "outer_rows_observed": 0,
        "target_ttc_values_read": False,
        "precision_evaluated": False,
        "gpu_used": False,
        "training_started": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-root", type=Path, required=True)
    parser.add_argument("--teacher-source-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--outer-fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-rows", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    receipt = build_outer_role_receipt(
        event_root=args.event_root,
        teacher_source_root=args.teacher_source_root,
        protocol_path=args.protocol,
        config_path=args.config,
        outer_fold=args.outer_fold,
        seed=args.seed,
    )
    probe = probe_outer_role(
        receipt=receipt,
        event_root=args.event_root,
        teacher_source_root=args.teacher_source_root,
        max_rows=args.max_rows,
    )
    payload = {"role_receipt": receipt, "cpu_probe": probe}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "OUTER_EVENT_TEACHER_ROLE.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
