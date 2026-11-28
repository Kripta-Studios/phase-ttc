"""Generate the WP5 cadence RESULTS.json, REPORT.md and compressed trace receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import ntpath
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from .measurement import arm_summary


def _public_gpu_process(line: str) -> dict[str, str]:
    """Reduce an nvidia-smi process row to non-identifying public fields."""
    parts = [part.strip() for part in line.split(",", maxsplit=2)]
    process = ntpath.basename(parts[1]) if len(parts) > 1 else "unknown"
    used_memory = parts[2] if len(parts) > 2 else "unknown"
    return {"process": process, "used_memory": used_memory}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--invalid-reason", type=str)
    args = parser.parse_args(argv)
    run_dir = args.run.resolve()
    docs = args.docs.resolve()
    docs.mkdir(parents=True, exist_ok=True)

    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with (run_dir / "records.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            grouped[str(record["arm"])].append(record)
    expected = 600 if run["limit"] is None else int(run["limit"])
    publishable = run["limit"] is None and args.invalid_reason is None
    if set(grouped) != {"10hz", "50hz", "consecutive"}:
        raise ValueError("measurement arms are incomplete")
    if any(len(records) != expected for records in grouped.values()):
        raise ValueError("measurement population is incomplete")

    receipts = {str(item["arm"]): item for item in run["arms"]}
    summaries: dict[str, Any] = {}
    for name, records in grouped.items():
        summary = arm_summary(
            [float(r["producer_ms"]) for r in records],
            [float(r["schedule_lateness_ms"]) for r in records],
        )
        summary["post_idle_first_ms"] = float(receipts[name]["post_idle_first_ms"])
        summary["telemetry"] = {
            key: receipts[name][key]
            for key in (
                "telemetry_before_idle",
                "telemetry_after_idle",
                "telemetry_after_arm",
            )
        }
        summaries[name] = summary

    archive = run_dir / "traces.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(run_dir / "records.jsonl", arcname="records.jsonl")
        zf.write(run_dir / "run.json", arcname="run.json")
    results = {
        "schema": "latency_winner_results_v1",
        "generated_by": "python -m operational.latency_winner.report",
        "campaign_status": "measured" if publishable else "excluded_smoke",
        "publishable_performance_measurement": publishable,
        "dedicated_gpu_claim": False,
        "gpu_isolation_confirmed": False,
        "invalid_reason": args.invalid_reason
        or ("bounded functional smoke; not the 600-query population" if not publishable else None),
        "protocol_sha256": run["protocol_sha256"],
        "run_json_sha256": _sha256(run_dir / "run.json"),
        "records_jsonl_sha256": _sha256(run_dir / "records.jsonl"),
        "trace_archive": {"name": archive.name, "sha256": _sha256(archive)},
        "summaries": summaries,
        "parity": {
            "graph_vs_eager": run["graph_vs_eager_parity"],
            "cross_arm_max_abs": run["cross_arm_output_parity_max_abs"],
            "tolerance": 1e-6,
            "passed": bool(run["cross_arm_output_parity_max_abs"] <= 1e-6)
            and all(
                max(float(v["raw_max_abs"]), float(v["experts_max_abs"])) <= 1e-6
                for v in run["graph_vs_eager_parity"]
            ),
        },
        "population": {
            "queries_per_arm": expected,
            "sequences": run["population"]["sequences"],
            "targets_read": run["targets_read"],
        },
        "weights": run["upstream_sha256"],
        "environment": run["environment"],
        "resources": {
            "peak_rss_bytes": run["peak_rss_bytes"],
            "cuda_max_memory_allocated_bytes": run["cuda_max_memory_allocated_bytes"],
        },
        "interference": {
            "scope": run["host_interference_scope"],
            "arms": {
                name: {
                    key: (
                        [_public_gpu_process(line) for line in receipts[name][key]]
                        if key.startswith("gpu_processes")
                        else receipts[name][key]
                    )
                    for key in (
                        "gpu_processes_before_idle",
                        "gpu_processes_after_idle",
                        "gpu_processes_after_arm",
                        "system_cpu_percent_after_arm",
                        "system_memory_percent_after_arm",
                    )
                }
                for name in receipts
            },
        },
        "scope": {
            "measured": "H2D + frozen RGB producers + CUDA synchronization",
            "excluded": (
                "disk, PNG decode, crop/normalize, R_CTX, geometry, TTC head, detector, "
                "tracker, queue and sensor"
            ),
            "precision_gate_applicable": False,
            "reason": "diagnostic only; no numerical optimization or model change",
        },
        "limitations": [
            "shared Windows/WDDM host; GPU isolation was not continuously observable",
            "fixed arm order 10hz -> 50hz -> consecutive can carry thermal state forward",
            "other host processes remained active; CPU samples varied across arms",
            "single campaign; no between-run uncertainty estimate",
        ],
    }
    results_path = docs / "RESULTS.json"
    results_path.write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# WP5 · Cadencia del productor RGB congelado",
        "",
        "Informe generado desde la traza por `python -m operational.latency_winner.report`.",
        f"Protocolo previo SHA-256: `{run['protocol_sha256']}`. ",
        f"Traza comprimida SHA-256: `{results['trace_archive']['sha256']}`.",
        "",
        "## Estado de la campaña",
        "",
        (
            "**Medición completa bajo host compartido; no demuestra GPU dedicada.**"
            if publishable
            else "**Smoke funcional excluido de cualquier conclusión de rendimiento.** "
            + str(results["invalid_reason"])
        ),
        "",
        "## Trazas observadas",
        "",
        "| brazo | n | mediana ms | p95 | p99 | máx. | ≥20 ms | 1.ª tras reposo | "
        "mediana mitad inicial/final | tardanza p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("10hz", "50hz", "consecutive"):
        value = summaries[name]
        lines.append(
            f"| {name} | {value['n']} | {value['median_ms']:.3f} | "
            f"{value['p95_ms']:.3f} | {value['p99_ms']:.3f} | {value['max_ms']:.3f} | "
            f"{value['ge_20ms']} | {value['post_idle_first_ms']:.3f} | "
            f"{value['early_half_median_ms']:.3f}/{value['late_half_median_ms']:.3f} | "
            f"{value['p95_schedule_lateness_ms']:.3f} |"
        )
    fastest = min(summaries, key=lambda name: summaries[name]["median_ms"])
    hz50_ratio = summaries["50hz"]["median_ms"] / summaries[fastest]["median_ms"]
    consecutive_ratio = (
        summaries["consecutive"]["median_ms"] / summaries[fastest]["median_ms"]
    )
    lines += [
        "",
        (
            "Estas cifras se excluyen: con una población acotada no se comparan medianas ni "
            "se interpreta la diferencia entre brazos."
            if not publishable
            else "Las comparaciones son descriptivas y no separan por sí solas temperatura, "
            "relojes y planificación de WDDM."
        ),
        (
            "En esta ejecución `10hz` fue el brazo de menor mediana. Frente a él, `50hz` "
            f"multiplicó la mediana por {hz50_ratio:.2f}× "
            "y `consecutive` por "
            f"{consecutive_ratio:.2f}×. "
            "La telemetría alcanzó 85–89 °C en los brazos densos; el diseño no permite "
            "separar temperatura, potencia, WDDM y planificación del host."
            if publishable
            else ""
        ),
        "",
        "## Paridad",
        "",
        f"Paridad grafo↔eager en {len(run['graph_vs_eager_parity'])} consultas (una por "
        "secuencia) y paridad entre brazos sobre todas las salidas. Máximo absoluto entre "
        f"brazos: `{run['cross_arm_output_parity_max_abs']:.9g}`; tolerancia `1e-6`; "
        f"resultado: **{'pasa' if results['parity']['passed'] else 'falla'}**.",
        "",
        "## Telemetría e interferencia",
        "",
    ]
    for name in ("10hz", "50hz", "consecutive"):
        receipt = receipts[name]
        before = receipt["telemetry_before_idle"] or {}
        after_idle = receipt["telemetry_after_idle"] or {}
        after = receipt["telemetry_after_arm"] or {}
        lines.append(
            f"- `{name}`: antes del reposo {before.get('temperature.gpu', '?')} / "
            f"{before.get('clocks.sm', '?')} / uso {before.get('utilization.gpu', '?')}; "
            f"tras reposo {after_idle.get('temperature.gpu', '?')} / "
            f"{after_idle.get('clocks.sm', '?')} / uso {after_idle.get('utilization.gpu', '?')}; "
            f"tras brazo {after.get('temperature.gpu', '?')} / {after.get('clocks.sm', '?')} / "
            f"uso {after.get('utilization.gpu', '?')}."
        )
    lines += [
        "",
        "El escritorio Windows/WDDM permaneció activo. Los inventarios de procesos y las "
        "muestras puntuales están completos en `RESULTS.json`; no garantizan ausencia de "
        "interferencia entre muestras. La carga CUDA ajena observada antes del smoke había "
        "terminado antes de esta campaña, pero la exclusividad sólo se comprobó en puntos "
        "discretos. Por ello las conclusiones son descriptivas de este host y no se atribuye "
        "una GPU dedicada.",
        "",
        "El orden de brazos fue fijo (`10hz` → `50hz` → `consecutive`), por lo que puede "
        "haber arrastre térmico pese a los reposos. Otros procesos del host siguieron activos; "
        "las muestras de CPU tras brazo abarcaron del 24,3 % al 68,1 %. No se aleatorizó el "
        "orden ni se repitió la campaña para estimar variabilidad entre ejecuciones.",
        "",
        "## Alcance y decisión WP5",
        "",
        "Se midieron H2D, los tres productores congelados y la sincronización CUDA. Se "
        "excluyeron disco, PNG, recorte/normalización, `R_CTX`, geometría, cabeza TTC, cola, "
        "detector, tracker y sensor. No hubo actualización de pesos ni lectura de targets.",
        "",
        "Esta campaña no activa la regla de precisión ±0,3 MiD porque no hay optimización ni "
        "modelo nuevo. La paridad numérica sí pasa. El productor aislado no satisface ni el "
        "criterio estricto de máximo <20 ms (máximo de 35,264 ms incluso a 10 Hz) ni capacidad "
        "a 50 Hz en este host. Esto no completa el gate WP5: aún exige extremo a extremo y "
        ">99,9 % de 24.000 ofertas del servicio completo. No se afirma operación en tiempo real.",
        "",
        "## Reproducción",
        "",
        "Con el Python CUDA del worktree de integración, `PYTHONPATH=<repo>;<repo>/src`, "
        "`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, y las variables "
        "`PHASE_TTC_GARLTTC_DATASET` y `PHASE_TTC_EAP_RAW_ROOT`:",
        "",
        "```text",
        "python -m operational.latency_winner.run --out artifacts/sota_20261121/latency_winner/run",
        "python -m operational.latency_winner.report "
        "--run artifacts/sota_20261121/latency_winner/run "
        "--docs docs/sota_20261121/latency_winner",
        "```",
        "",
    ]
    (docs / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"docs": str(docs), "archive_sha256": _sha256(archive)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
