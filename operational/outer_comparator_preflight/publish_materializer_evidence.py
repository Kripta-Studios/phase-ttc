"""Publish sanitized evidence for an existing real-materializer technical shard."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .real_materializer_probe import file_sha256, validate_probe_receipt


def _report(payload: dict[str, Any]) -> str:
    receipt = payload["receipt"]
    return "\n".join(
        [
            "# Probe del materializador rotatorio real",
            "",
            f"**Estado técnico:** `{payload['status']}`.",
            "",
            "Este probe invocó directamente "
            "`scripts.materialize_garlttc_rotating_cache._materialize_records`; el probe "
            "anterior basado en `operational.matched_outer.io_probe` no validaba ese entry point.",
            "",
            f"- Filas reales: {receipt['audit']['record_count']} ("
            f"{receipt['audit']['train_rows']} train, {receipt['audit']['outer_rows']} outer-0).",
            f"- Shard: {receipt['shard_bytes']} bytes, SHA-256 "
            f"`{receipt['shard_sha256']}`.",
            f"- Config SHA-256: `{receipt['config_sha256']}`.",
            f"- Split SHA-256: `{receipt['split_sha256']}`.",
            f"- Protocolo SHA-256: `{receipt['protocol_sha256']}`.",
            f"- Identidades únicas: {receipt['audit']['unique_identity_count']}/"
            f"{receipt['audit']['identity_count']}.",
            "- CPU, un trabajador, sin GPU, entrenamiento ni evaluación de precisión.",
            "",
            "## Reproducción",
            "",
            "PowerShell, desde la raíz del repositorio:",
            "",
            "```powershell",
            "$env:CUDA_VISIBLE_DEVICES = ''",
            "$env:PYTHONPATH = \"<repo>;<repo>\\src;"
            "<repo>\\artifacts\\post_v18_transfer_20261017\\runtime_deps\"",
            "& $env:PHASE_TTC_TORCH_PYTHON -m "
            "operational.outer_comparator_preflight.real_materializer_probe `",
            "  --eap-root $env:PHASE_TTC_EAP_ROOT `",
            "  --garlttc-root $env:PHASE_TTC_GARLTTC_DATASET `",
            "  --protocol docs\\sota_20261121\\matched_outer\\PROTOCOL.json `",
            "  --output-dir (Join-Path $env:PHASE_TTC_WP1_SCRATCH 'real_materializer_probe') `",
            "  --outer-fold 0",
            "```",
            "",
            "`PHASE_TTC_TORCH_PYTHON` debe señalar al Python funcional con PyTorch; "
            "`PHASE_TTC_WP1_SCRATCH` debe estar en un único volumen con reserva.",
            "",
            "## Límite",
            "",
            "La guarda `validate_rotation_key` existe, pero aún no está conectada a un "
            "consumidor. Este shard crudo no tiene checkpoint productor ni clave completa y no "
            "es una caché de entrenamiento reutilizable. `training_ready=false`.",
            "",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    shard_hash = file_sha256(args.shard)
    valid = validate_probe_receipt(
        receipt, shard_sha256=shard_hash, shard_bytes=args.shard.stat().st_size
    )
    payload = {
        "artifact_type": "phase_ttc_real_materializer_evidence_v1",
        "status": "PASS" if valid else "FAIL",
        "receipt_sha256": file_sha256(args.receipt),
        "receipt": receipt,
        "evidence_scope": "bounded technical shard only",
        "training_ready": False,
        "rotation_key_guard_connected": False,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "REAL_MATERIALIZER_EVIDENCE.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "REAL_MATERIALIZER_REPORT.md").write_text(
        _report(payload), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
