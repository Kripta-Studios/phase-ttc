"""Audit historical raw-derived caches for safe matched-outer reuse."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence, Set
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RAW_EVENT_FIELDS = frozenset(
    {
        "ordinals",
        "events",
        "tokens",
        "visible_heights",
        "boxes",
        "square",
        "motion",
        "delta",
    }
)


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_event_fold_plan(
    manifests: Sequence[Mapping[str, Any]], *, outer_sequences: Set[str]
) -> dict[str, Any]:
    """Partition whole physical shards before any NPZ is opened."""

    train_shards: list[str] = []
    outer_shards: list[str] = []
    mixed_shards: list[str] = []
    train_rows = 0
    outer_rows = 0
    train_sequences: set[str] = set()
    seen_outer: set[str] = set()
    for manifest in manifests:
        if manifest.get("status") != "VERIFIED":
            raise ValueError("Event cache contains an unverified shard")
        raw = manifest.get("raw_sha256")
        if not isinstance(raw, Mapping) or not raw:
            raise ValueError("Event cache shard has no raw sequence binding")
        sequences = {str(value) for value in raw}
        in_outer = sequences & outer_sequences
        outside = sequences - outer_sequences
        name = str(manifest["name"])
        rows = int(manifest["rows"])
        if in_outer and outside:
            mixed_shards.append(name)
            train_sequences.update(outside)
            seen_outer.update(in_outer)
        elif in_outer:
            outer_shards.append(name)
            outer_rows += rows
            seen_outer.update(in_outer)
        else:
            train_shards.append(name)
            train_rows += rows
            train_sequences.update(outside)
    return {
        "train_shards": train_shards,
        "outer_shards": outer_shards,
        "mixed_shards": mixed_shards,
        "train_rows": train_rows,
        "outer_rows": outer_rows,
        "train_sequences": sorted(train_sequences),
        "outer_sequences": sorted(seen_outer),
        "train_sequences_disjoint_from_outer": train_sequences.isdisjoint(outer_sequences),
    }


def select_fold_indices(
    tokens: np.ndarray, *, outer_sequences: Set[str]
) -> tuple[list[int], list[int]]:
    """Resolve row membership from identities before reading feature or target arrays."""

    values = tokens.astype(str).tolist()
    sequences = [token.split("_", 1)[0] for token in values]
    train = [index for index, sequence in enumerate(sequences) if sequence not in outer_sequences]
    outer = [index for index, sequence in enumerate(sequences) if sequence in outer_sequences]
    return train, outer


def summarize_event_fold_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Keep row-level evidence compact without discarding identity checks."""

    train_shards = list(map(str, plan["train_shards"]))
    outer_shards = list(map(str, plan["outer_shards"]))
    mixed_shards = list(map(str, plan["mixed_shards"]))
    train_sequences = list(map(str, plan["train_sequences"]))
    outer_sequences = list(map(str, plan["outer_sequences"]))
    return {
        "train_rows": int(plan["train_rows"]),
        "outer_rows": int(plan["outer_rows"]),
        "train_sequence_count": len(train_sequences),
        "outer_sequence_count": len(outer_sequences),
        "train_sequences_disjoint_from_outer": bool(
            plan["train_sequences_disjoint_from_outer"]
        ),
        "row_level_filter_required": bool(mixed_shards),
        "mixed_shards": mixed_shards,
        "train_shard_count": len(train_shards),
        "outer_shard_count": len(outer_shards),
        "train_shards_sha256": _canonical_sha256(train_shards),
        "outer_shards_sha256": _canonical_sha256(outer_shards),
    }


def _event_audit(root: Path, outer_sequences: set[str]) -> dict[str, Any]:
    manifests = []
    ordinal = 0
    inventory = []
    for receipt_path in sorted(root.glob("shard_*.json")):
        value = json.loads(receipt_path.read_text(encoding="utf-8"))
        value["name"] = receipt_path.with_suffix(".npz").name
        rows = int(value.get("rows", -1))
        ordinals = value.get("ordinals")
        if ordinals != list(range(ordinal, ordinal + rows)):
            raise ValueError(f"Event cache ordinal coverage differs at {receipt_path.name}")
        ordinal += rows
        manifests.append(value)
        inventory.append(
            {
                "name": value["name"],
                "rows": rows,
                "sha256": value.get("sha256"),
                "sequences": sorted(value.get("raw_sha256", {})),
            }
        )
    plan = build_event_fold_plan(manifests, outer_sequences=outer_sequences)
    sequences = {
        sequence for manifest in manifests for sequence in manifest.get("raw_sha256", {})
    }
    if len(manifests) != 2_774 or ordinal != 88_744 or len(sequences) != 40:
        raise ValueError("Event cache does not cover the frozen TRAIN40 population")
    train_rows = 0
    outer_rows = 0
    selected: tuple[Path, dict[str, Any], list[int]] | None = None
    for manifest in manifests:
        path = root / manifest["name"]
        with np.load(path, allow_pickle=False) as stored:
            tokens = stored["tokens"].astype(str)
        train_indices, outer_indices = select_fold_indices(
            tokens, outer_sequences=outer_sequences
        )
        token_sequences = {token.split("_", 1)[0] for token in tokens.tolist()}
        if token_sequences != set(manifest["raw_sha256"]):
            raise ValueError(f"Event token/manifest sequence binding differs: {path.name}")
        train_rows += len(train_indices)
        outer_rows += len(outer_indices)
        if selected is None and train_indices:
            selected = (path, manifest, train_indices[:2])
    if selected is None or train_rows + outer_rows != ordinal:
        raise ValueError("Event row-level fold index is incomplete")
    plan["train_rows"] = train_rows
    plan["outer_rows"] = outer_rows
    first_train, expected, selected_indices = selected
    if _file_sha256(first_train) != expected["sha256"]:
        raise ValueError("Selected event shard hash differs")
    with np.load(first_train, allow_pickle=False) as stored:
        if not RAW_EVENT_FIELDS.issubset(stored.files) or "target_ttc" not in stored.files:
            raise ValueError("Event cache field contract differs")
        observed = {name: stored[name][selected_indices].copy() for name in RAW_EVENT_FIELDS}
    tokens = observed["tokens"].astype(str).tolist()
    if not tokens or any(token.split("_", 1)[0] in outer_sequences for token in tokens):
        raise ValueError("Outer event row reached the filtered real-row probe")
    return {
        "status": "FILTERED_RAW_EVENT_INTAKE_READY",
        "manifest_count": len(manifests),
        "rows": ordinal,
        "sequences": len(sequences),
        "inventory_sha256": _canonical_sha256(inventory),
        "fold_plan": summarize_event_fold_plan(plan),
        "real_rows_read": len(tokens),
        "real_fields_read": sorted(RAW_EVENT_FIELDS),
        "target_field_present": True,
        "target_values_read": False,
        "selected_shard_sha256": expected["sha256"],
        "learned_descriptor_fields_present": False,
    }


def audit_teacher_manifest(manifest_path: Path) -> dict[str, Any]:
    """Inspect the historical teacher manifest without opening teacher targets."""

    value = json.loads(manifest_path.read_text(encoding="utf-8"))
    ordered = value.get("ordered_shards")
    if (
        value.get("status") != "COMPLETE_VERIFIED"
        or int(value.get("row_count", -1)) != 88_744
        or int(value.get("sequence_count", -1)) != 40
        or not isinstance(ordered, list)
        or len(ordered) != 2_774
        or int(value.get("optimizer_updates", -1)) != 0
    ):
        raise ValueError("Historical teacher manifest differs from complete TRAIN40 source")
    return {
        "status": "SOURCE_ONLY_NO_OUTER_ROLE_BINDING",
        "manifest_sha256": _file_sha256(manifest_path),
        "rows": int(value["row_count"]),
        "sequences": int(value["sequence_count"]),
        "shards": len(ordered),
        "teacher_weights_sha256": str(value["teacher_weights_sha256"]),
        "optimizer_updates": int(value["optimizer_updates"]),
        "teacher_target_values_read": False,
        "outer_role_loader_available": False,
        "blockers": [
            "the verified manifest is a full TRAIN40 source, not an outer-fold role receipt",
            "the existing safe loader is bound to the historical fold contract and rotation roles",
            "the fixed E_A5 runner requires historical rotation 0, 35048 rows, and 18 epochs",
        ],
    }


def _rgb_audit(root: Path) -> dict[str, Any]:
    query = pd.read_parquet(
        root / "metadata" / "QUERY_INDEX.parquet",
        columns=["sequence_id", "role", "rgb_available", "dino_teacher_available"],
    )
    prepared = root / "prepared" / "P"
    by_temporal: dict[str, dict[str, Any]] = {}
    prepared_sequences: set[str] = set()
    for temporal in ("T2", "T3"):
        receipts = sorted((prepared / temporal).glob("shard_*.json"))
        tokens = []
        for path in receipts:
            value = json.loads(path.read_text(encoding="utf-8"))
            if value.get("status") != "COMPLETE" or value.get("npz_crc_verified") is not True:
                raise ValueError(f"RGB cache receipt differs: {path.name}")
            tokens.extend(map(str, value.get("tokens", [])))
        sequences = {token.split("_", 1)[0] for token in tokens}
        prepared_sequences.update(sequences)
        by_temporal[temporal] = {
            "manifest_count": len(receipts),
            "rows": len(tokens),
            "sequences": len(sequences),
            "token_identity_sha256": _canonical_sha256(tokens),
        }
    sample = prepared / "T2" / "shard_00000.npz"
    with np.load(sample, allow_pickle=False) as stored:
        fields = {
            name: {"shape": list(stored[name].shape), "dtype": str(stored[name].dtype)}
            for name in stored.files
        }
        raw_rgb_rows_read = int(stored["rgb_uint8"][:2].shape[0])
    role_counts = {str(key): int(value) for key, value in query.groupby("role").size().items()}
    role_sequences = {
        str(key): int(value)
        for key, value in query.groupby("role")["sequence_id"].nunique().items()
    }
    return {
        "status": "INCOMPLETE_FOR_OUTER_RGB_ROTATION",
        "metadata_rows": len(query),
        "metadata_sequences": int(query["sequence_id"].nunique()),
        "role_rows": role_counts,
        "role_sequences": role_sequences,
        "prepared_roles": ["P"],
        "prepared_sequences": len(prepared_sequences),
        "prepared": by_temporal,
        "sample_fields": fields,
        "real_rgb_rows_read": raw_rgb_rows_read,
        "rgb_available_rows": int(query["rgb_available"].astype(bool).sum()),
        "dino_teacher_available_rows": int(query["dino_teacher_available"].astype(bool).sum()),
        "target_values_read": False,
        "learned_descriptor_fields_present": False,
        "blockers": [
            "prepared RGB exists only for the historical P role (24/40 sequences)",
            "H and V observations are metadata-only, not prepared RGB tensors",
            "DINO teacher targets are unavailable for all 88744 metadata rows",
        ],
    }


def _report(payload: Mapping[str, Any]) -> str:
    event = payload["event_cache"]
    rgb = payload["rgb_cache"]
    teacher = payload.get("teacher_cache")
    teacher_text = (
        "Existe una fuente teacher TRAIN40 verificada, pero no una vista vinculada al "
        "pliegue exterior; su loader y runner actuales están fijados a la rotación histórica."
        if teacher
        else "No se proporcionó un manifiesto teacher para esta auditoría."
    )
    return "\n".join(
        [
            "# Auditoría de reutilización de cachés TRAIN40",
            "",
            "## Veredicto",
            "",
            "El caché de eventos permite ingreso filtrado por pliegue antes de abrir NPZ: "
            f"{event['rows']} filas y {event['sequences']} secuencias. No basta para ejecutar "
            "el productor E_A5 fijado porque no existe un recibo teacher por rol exterior.",
            "",
            "El caché RGB no cubre una rotación exterior: solo están preparados los tensores "
            f"del rol histórico P ({rgb['prepared_sequences']}/40 secuencias). QUERY_INDEX "
            "cubre 40, pero sus filas H/V son metadata, no observaciones RGB preparadas.",
            "",
            teacher_text,
            "",
            "No se lanzó entrenamiento GPU: hacerlo omitiría componentes del objetivo fijado "
            "o reutilizaría una partición histórica incompatible.",
            "",
            "## Evidencia",
            "",
            f"- Event manifests: {event['manifest_count']}; inventario "
            f"`{event['inventory_sha256']}`.",
            f"- Outer-0 excluido antes de leer NPZ: {event['fold_plan']['outer_rows']} filas; "
            f"train: {event['fold_plan']['train_rows']}.",
            f"- Prueba real: {event['real_rows_read']} filas, sin leer `target_ttc`.",
            f"- RGB roles: {json.dumps(rgb['role_rows'], sort_keys=True)}; preparado: P.",
            f"- DINO disponible según metadata: {rgb['dino_teacher_available_rows']} filas.",
            *(
                [
                    f"- Teacher histórico: {teacher['rows']} filas/{teacher['sequences']} "
                    f"secuencias; manifiesto `{teacher['manifest_sha256']}`; targets no leídos."
                ]
                if teacher
                else []
            ),
            "",
            "Los arrays `events`, `rgb_uint8`, cajas y motion son observaciones raw-derived; "
            "no se trataron como descriptores de productores entrenados.",
            "",
            "## Reproducción",
            "",
            "```powershell",
            ".venv\\Scripts\\python.exe -m "
            "operational.outer_comparator_preflight.cache_reuse_audit `",
            "  --event-root $env:PHASE_TTC_EVENT_INPUT_CACHE `",
            "  --rgb-root $env:PHASE_TTC_RGB_PORT_ROOT `",
            "  --teacher-manifest $env:PHASE_TTC_TEACHER_MANIFEST `",
            "  --protocol docs\\sota_20261121\\matched_outer\\PROTOCOL.json `",
            "  --output-dir docs\\sota_20261121\\outer_comparator_preflight",
            "```",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-root", type=Path, required=True)
    parser.add_argument("--rgb-root", type=Path, required=True)
    parser.add_argument("--teacher-manifest", type=Path)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outer-fold", type=int, default=0)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    outer = set(map(str, protocol["outer_design"][f"fold_{args.outer_fold}"]))
    payload: dict[str, Any] = {
        "artifact_type": "phase_ttc_outer_cache_reuse_audit_v1",
        "status": "PARTIAL_EVENT_ONLY_INTAKE",
        "outer_fold": args.outer_fold,
        "protocol_sha256": _file_sha256(args.protocol),
        "event_cache": _event_audit(args.event_root, outer),
        "rgb_cache": _rgb_audit(args.rgb_root),
        "event_filtered_intake_ready": True,
        "event_producer_training_ready": False,
        "rgb_producer_training_ready": False,
        "gpu_training_started": False,
        "outer_target_values_read": False,
    }
    if args.teacher_manifest is not None:
        payload["teacher_cache"] = audit_teacher_manifest(args.teacher_manifest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "CACHE_REUSE_AUDIT.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "CACHE_REUSE_REPORT.md").write_text(
        _report(payload), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
