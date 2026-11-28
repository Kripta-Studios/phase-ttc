"""Inspect WP1 data, API and single-volume storage readiness without reading media."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REQUIRED_RESOURCE_ENV = (
    "PHASE_TTC_GARLTTC_DATASET",
    "PHASE_TTC_GARLTTC_BENCHMARK",
    "PHASE_TTC_EAP_ROOT",
)
DEFAULT_RETAINED_BYTES = 56_883_927_816
DEFAULT_ROWS = 88_744
DEFAULT_SHARD_ROWS = 256
DEFAULT_RESERVE_BYTES = 10 * 1024**3
ROTATION_KEY_FIELDS = (
    "protocol_sha256",
    "outer_fold",
    "inner_fold_or_refit",
    "seed",
    "producer_weight_sha256",
    "modality",
    "history_budget_ms",
    "config_sha256",
    "split_sha256",
)


@dataclass(frozen=True)
class StorageCandidate:
    """Sanitized capacity of one candidate scratch volume."""

    label: str
    free_bytes: int
    volume: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_official_layout(
    *,
    garlttc_root: Path,
    eap_root: Path,
    release_root: Path,
    protocol_sequences: Sequence[str],
) -> dict[str, Any]:
    """Validate public dataset/release structure without serializing local paths."""

    data_parquet = garlttc_root / "data" / "train.parquet"
    annotations_parquet = garlttc_root / "annotations" / "train.parquet"
    checks = {
        "garl_data_parquet": data_parquet.is_file(),
        "garl_annotations_parquet": annotations_parquet.is_file(),
        "release_model_package": (release_root / "garl_ttc").is_dir(),
        "release_benchmark_package": (release_root / "garl_ttc_benchmark").is_dir(),
    }
    missing_sequences = []
    for sequence in protocol_sequences:
        sequence_dir = eap_root / "data" / "train" / sequence
        if not (sequence_dir / "events.h5").is_file() or not any(
            (sequence_dir / "rgb_shards").glob("*.tar")
        ):
            missing_sequences.append(sequence)
    hashes = {}
    if checks["garl_data_parquet"]:
        hashes["garl_data_sha256"] = _sha256(data_parquet)
    if checks["garl_annotations_parquet"]:
        hashes["garl_annotations_sha256"] = _sha256(annotations_parquet)
    ready = all(checks.values()) and not missing_sequences
    return {
        "status": "READY" if ready else "BLOCKED_LAYOUT",
        "checks": checks,
        "protocol_sequences_expected": len(protocol_sequences),
        "protocol_sequences_present": len(protocol_sequences) - len(missing_sequences),
        "missing_protocol_sequences": sorted(missing_sequences),
        "hashes": hashes,
    }


def validate_rotation_key(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Require the complete immutable identity before a rotating cache is reusable."""

    missing = [field for field in ROTATION_KEY_FIELDS if field not in raw]
    if missing:
        raise ValueError(f"Rotation key misses required fields: {', '.join(missing)}")
    for field in (
        "protocol_sha256",
        "producer_weight_sha256",
        "config_sha256",
        "split_sha256",
    ):
        value = str(raw[field])
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError(f"{field} must be a lowercase SHA-256")
    outer_fold = int(raw["outer_fold"])
    inner = str(raw["inner_fold_or_refit"])
    seed = int(raw["seed"])
    history = int(raw["history_budget_ms"])
    modality = str(raw["modality"]).strip()
    if outer_fold not in range(5):
        raise ValueError("outer_fold must be in [0, 4]")
    if inner not in {"inner0", "inner1", "inner2", "inner3", "refit"}:
        raise ValueError("inner_fold_or_refit must name inner0..inner3 or refit")
    if seed not in {7, 13, 21}:
        raise ValueError("seed is outside the frozen protocol")
    if history <= 0 or not modality:
        raise ValueError("history_budget_ms and modality must be defined")
    normalized = {field: raw[field] for field in ROTATION_KEY_FIELDS}
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "status": "READY",
        "fields": normalized,
        "cache_key_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def inspect_resource_roots(
    names: Sequence[str],
    *,
    environ: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Report configured/existing roots without serializing their private values."""

    values = os.environ if environ is None else environ
    result = []
    for name in names:
        raw = values.get(name, "").strip()
        result.append(
            {
                "name": name,
                "configured": bool(raw),
                "exists": bool(raw and Path(raw).exists()),
            }
        )
    return result


def _existing_anchor(path: Path) -> Path:
    candidate = path.resolve()
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    if not candidate.exists():
        raise FileNotFoundError(f"No existing ancestor for scratch candidate {path}")
    return candidate


def inventory_storage(paths: Sequence[Path]) -> list[StorageCandidate]:
    """Inventory each distinct filesystem volume, without exposing absolute paths."""

    by_volume: dict[str, StorageCandidate] = {}
    for index, path in enumerate(paths, start=1):
        anchor = _existing_anchor(path)
        volume = anchor.drive.upper() or anchor.anchor
        free = int(shutil.disk_usage(anchor).free)
        candidate = StorageCandidate(f"scratch_{index}", free, volume)
        previous = by_volume.get(volume)
        if previous is None or candidate.free_bytes > previous.free_bytes:
            by_volume[volume] = candidate
    return list(by_volume.values())


def choose_storage(
    candidates: Sequence[StorageCandidate],
    *,
    retained_bytes: int,
    rotating_peak_bytes: int,
    reserve_bytes: int,
) -> dict[str, Any]:
    """Choose one volume; never aggregate capacity across filesystem boundaries."""

    if min(retained_bytes, rotating_peak_bytes) <= 0 or reserve_bytes < 0:
        raise ValueError("Storage estimates must be positive and reserve non-negative")
    ordered = sorted(candidates, key=lambda item: item.free_bytes, reverse=True)
    for mode, required in (("retained", retained_bytes), ("rotating", rotating_peak_bytes)):
        for candidate in ordered:
            if required <= max(candidate.free_bytes - reserve_bytes, 0):
                return {
                    "status": f"READY_{mode.upper()}",
                    "mode": mode,
                    "volume": candidate.volume,
                    "required_bytes": required,
                    "free_bytes": candidate.free_bytes,
                    "reserve_bytes": reserve_bytes,
                }
    return {
        "status": "BLOCKED_STORAGE",
        "mode": None,
        "volume": None,
        "required_bytes": min(retained_bytes, rotating_peak_bytes),
        "free_bytes": max((item.free_bytes for item in ordered), default=0),
        "reserve_bytes": reserve_bytes,
    }


def inspect_mask_reader_call(script: Path) -> dict[str, Any]:
    """Check that every direct row materializer call follows the current API."""

    tree = ast.parse(script.read_text(encoding="utf-8"), filename=script.name)
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_materialize_row"
    ]
    explicit = sum(
        any(keyword.arg == "mask_reader" for keyword in call.keywords) for call in calls
    )
    ready = bool(calls) and explicit == len(calls)
    return {
        "status": "READY" if ready else "BLOCKED_API_MISMATCH",
        "calls": len(calls),
        "calls_with_explicit_mask_reader": explicit,
        "required_change": None
        if ready
        else "Pass mask_reader=None to every direct _materialize_row call.",
    }


def assess_preflight(
    *,
    resources: Sequence[Mapping[str, Any]],
    storage: Mapping[str, Any],
    materializer: Mapping[str, Any],
) -> dict[str, Any]:
    """Combine read-only gates while recording that no scientific data was opened."""

    blockers = [
        f"resource_missing:{item['name']}"
        for item in resources
        if not item.get("configured") or not item.get("exists")
    ]
    if not str(storage.get("status", "")).startswith("READY_"):
        blockers.append(f"storage:{storage.get('status', 'UNKNOWN')}")
    if materializer.get("status") != "READY":
        blockers.append(f"materializer:{materializer.get('status', 'UNKNOWN')}")
    return {
        "artifact_type": "phase_ttc_outer_comparator_preflight_v1",
        "status": "TECHNICAL_SHARD_ADMISSIBLE" if not blockers else "PREPARATION_BLOCKED",
        "blockers": blockers,
        "resources": list(resources),
        "storage": dict(storage),
        "materializer": dict(materializer),
        "labels_read": False,
        "media_read": False,
        "training_started": False,
        "training_ready": False,
        "rotation_consumer_verified": False,
        "complete_rotation_key_verified": False,
        "gpu_probed": False,
        "scope": (
            "read-only technical-shard admission only; no rotating consumer, complete cache "
            "key, accuracy, media, label, GPU or training claim"
        ),
    }


def render_report(payload: Mapping[str, Any]) -> str:
    """Render a concise Spanish report backed by the JSON payload."""

    storage = payload["storage"]
    resources = payload["resources"]
    lines = [
        "# Preflight de la comparación exterior",
        "",
        f"**Estado:** `{payload['status']}`.",
        "",
        "Este chequeo es de solo lectura: no abrió medios ni etiquetas, no sondeó GPU y no "
        "inició entrenamiento.",
        "",
        "## Recursos",
        "",
        "| Variable | Configurada | Existe |",
        "|---|---:|---:|",
    ]
    lines.extend(
        f"| `{item['name']}` | {str(item['configured']).lower()} | "
        f"{str(item['exists']).lower()} |"
        for item in resources
    )
    lines.extend(
        [
            "",
            "## Almacenamiento",
            "",
            f"- Decisión: `{storage['status']}`.",
            f"- Modo admisible: `{storage.get('mode')}`.",
            f"- Volumen único: `{storage.get('volume')}`; no se suma espacio de "
            "volúmenes distintos.",
            f"- Necesidad: {storage['required_bytes'] / 1024**3:.2f} GiB; "
            f"libre observado: {storage['free_bytes'] / 1024**3:.2f} GiB; "
            f"reserva: {storage['reserve_bytes'] / 1024**3:.2f} GiB.",
            "",
            "## Bloqueos y siguiente paso",
            "",
        ]
    )
    blockers = payload["blockers"]
    lines.extend(f"- `{blocker}`" for blocker in blockers or ["ninguno"])
    if any(str(item).startswith("materializer:") for item in blockers):
        lines.append(
            "- Corregir el adaptador para pasar `mask_reader=None` y repetir este preflight."
        )
    if any(str(item).startswith("resource_missing:") for item in blockers):
        lines.append(
            "- Configurar las raíces indicadas en el proceso que vaya a materializar la caché."
        )
    if not blockers:
        lines.append(
            "- Solo se admite un shard técnico acotado. Falta un consumidor rotatorio con "
            "salida verificada y una clave completa ligada a config, split y productor."
        )
    lines.extend(
        [
            "",
            "La rotación completa continúa requiriendo ventana GPU dedicada y medición de "
            "una época "
            "real por productor; este preflight no concede esa autorización.",
            "",
            "## Reproducción",
            "",
            "```powershell",
            ".venv\\Scripts\\python.exe -m operational.outer_comparator_preflight.preflight `",
            "  --scratch-root $env:PHASE_TTC_WP1_SCRATCH `",
            "  --materializer scripts\\materialize_garlttc_rotating_cache.py `",
            "  --output-dir docs\\sota_20261121\\outer_comparator_preflight",
            "```",
            "",
            "El comando exacto del shard que ejercita `_materialize_records` está en "
            "`REAL_MATERIALIZER_REPORT.md`; usa raíces por variable de entorno y no contiene "
            "rutas privadas.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-root", action="append", type=Path, required=True)
    parser.add_argument(
        "--materializer",
        type=Path,
        default=Path("scripts/materialize_garlttc_rotating_cache.py"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--retained-bytes", type=int, default=DEFAULT_RETAINED_BYTES)
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--shard-rows", type=int, default=DEFAULT_SHARD_ROWS)
    args = parser.parse_args()

    rotating_peak = (args.retained_bytes * args.shard_rows + args.rows - 1) // args.rows
    resources = inspect_resource_roots(REQUIRED_RESOURCE_ENV)
    candidates = inventory_storage(args.scratch_root)
    storage = choose_storage(
        candidates,
        retained_bytes=args.retained_bytes,
        rotating_peak_bytes=rotating_peak,
        reserve_bytes=DEFAULT_RESERVE_BYTES,
    )
    materializer = inspect_mask_reader_call(args.materializer)
    payload = assess_preflight(
        resources=resources,
        storage=storage,
        materializer=materializer,
    )
    payload["storage_candidates"] = [asdict(item) for item in candidates]
    payload["estimates"] = {
        "retained_bytes": args.retained_bytes,
        "rotating_peak_bytes": rotating_peak,
        "rows": args.rows,
        "shard_rows": args.shard_rows,
        "source": "docs/sota_20261121/matched_outer/SUMMARY.json",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "PREFLIGHT.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "REPORT.md").write_text(render_report(payload), encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if payload["status"] == "TECHNICAL_SHARD_ADMISSIBLE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
