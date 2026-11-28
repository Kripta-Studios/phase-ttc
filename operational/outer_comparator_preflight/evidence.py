"""Seal a bounded real-media shard without inspecting predictions or TTC targets."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from .preflight import inspect_official_layout
from .shard_audit import audit_probe_records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _report(payload: dict[str, Any]) -> str:
    audit = payload["shard_audit"]
    receipt = payload["probe_receipt"]
    layout = payload["official_layout"]
    return "\n".join(
        [
            "# Evidencia del shard real acotado",
            "",
            f"**Estado:** `{payload['status']}`.",
            "",
            "Se materializaron dos filas de medios públicos en CPU: una de entrenamiento y "
            "una del bloque exterior 0. No se entrenó, no se usó GPU y no se calculó precisión.",
            "",
            f"- Filas: {audit['record_count']} ({audit['train_rows']} train, "
            f"{audit['outer_rows']} exterior).",
            f"- Exclusión por secuencia: `{audit['train_sequences_disjoint_from_outer']}`.",
            f"- Identidades únicas: {audit['unique_identity_count']}/{audit['identity_count']}.",
            f"- SHA-256 de identidades: `{audit['row_identity_sha256']}`.",
            f"- SHA-256 del shard: `{payload['hashes']['shard_sha256']}`.",
            f"- Volumen scratch: `{payload['scratch_volume']}`.",
            f"- RSS pico: {receipt['peak_rss_bytes'] / 1024**3:.2f} GiB; VRAM pico: 0.",
            f"- Secuencias oficiales presentes: {layout['protocol_sequences_present']}/"
            f"{layout['protocol_sequences_expected']}.",
            "",
            "El shard contiene etiquetas necesarias para la futura caché de entrenamiento, pero "
            "la auditoría no leyó valores de target ni produjo métricas.",
            "Este PASS es exclusivamente del shard técnico: no autoriza entrenamiento ni la "
            "rotación completa.",
            "",
            "## Qué falta",
            "",
            "- Crear manifiestos por `outer_fold` e `inner_fold_or_refit` ligados al hash del "
            "protocolo y del productor.",
            "- Implementar el consumidor rotatorio que entrene y confirme cada shard antes de "
            "eliminarlo.",
            "- Medir una época GPU dedicada por productor antes de autorizar la rotación completa.",
            "- Completar productores PHASE y Garl por pliegue y verificar sus listas de "
            "secuencias vistas/excluidas.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--garlttc-root", type=Path, required=True)
    parser.add_argument("--eap-root", type=Path, required=True)
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--probe-receipt", type=Path, required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    receipt = json.loads(args.probe_receipt.read_text(encoding="utf-8"))
    outer_fold = int(receipt["outer_fold"])
    design = protocol["outer_design"]
    all_sequences = tuple(
        str(sequence)
        for fold in range(int(design["folds"]))
        for sequence in design[f"fold_{fold}"]
    )
    outer_sequences = set(map(str, design[f"fold_{outer_fold}"]))

    import torch

    with gzip.open(args.shard, "rb") as stream:
        records = torch.load(stream, map_location="cpu", weights_only=False)
    audit = audit_probe_records(
        records,
        outer_sequences=outer_sequences,
        expected_train_rows=int(receipt["roles"]["train"]),
        expected_outer_rows=int(receipt["roles"]["outer"]),
    )
    del records
    layout = inspect_official_layout(
        garlttc_root=args.garlttc_root,
        eap_root=args.eap_root,
        release_root=args.release_root,
        protocol_sequences=all_sequences,
    )
    protocol_hash = _sha256(args.protocol)
    receipt_ok = (
        receipt.get("status") == "completed_bounded_probe"
        and receipt.get("cpu_only") is True
        and receipt.get("protocol_sha256") == protocol_hash
        and int(receipt["projection"]["source_rows"]) == 88_744
        and int(receipt["media_to_cache"]["peak_vram_bytes"]) == 0
        and int(receipt["cache_read"]["peak_vram_bytes"]) == 0
        and int(receipt["resume"]["shard_bytes"]) == args.shard.stat().st_size
    )
    passed = audit["status"] == "PASS" and layout["status"] == "READY" and receipt_ok
    payload = {
        "artifact_type": "phase_ttc_outer_comparator_real_shard_evidence_v1",
        "status": "PASS" if passed else "FAIL",
        "official_layout": layout,
        "shard_audit": audit,
        "probe_receipt": {
            "status": receipt["status"],
            "cpu_only": receipt["cpu_only"],
            "rows": receipt["media_to_cache"]["rows"],
            "bytes": receipt["media_to_cache"]["bytes_written"],
            "wall_seconds": receipt["media_to_cache"]["wall_seconds"],
            "peak_rss_bytes": receipt["media_to_cache"]["peak_rss_bytes"],
            "peak_vram_bytes": receipt["media_to_cache"]["peak_vram_bytes"],
            "source_rows_validated": receipt["projection"]["source_rows"],
            "receipt_contract_passed": receipt_ok,
        },
        "hashes": {
            "protocol_sha256": protocol_hash,
            "probe_receipt_sha256": _sha256(args.probe_receipt),
            "shard_sha256": _sha256(args.shard),
        },
        "scratch_volume": args.shard.drive.upper() or "external",
        "labels_loaded_into_training_cache": True,
        "targets_inspected": False,
        "precision_evaluated": False,
        "training_started": False,
        "training_ready": False,
        "rotation_consumer_verified": False,
        "complete_rotation_key_verified": False,
        "missing_rotation_key_evidence": [
            "config_sha256",
            "split_sha256",
            "producer_weight_sha256",
            "inner_fold_or_refit",
        ],
        "admission_scope": "bounded technical shard only",
        "gpu_used": False,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "REAL_SHARD_EVIDENCE.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "REAL_SHARD_REPORT.md").write_text(
        _report(payload), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
