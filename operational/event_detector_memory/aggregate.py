"""Build the final exact-emitter and second-panel detector-memory report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from operational.detector.track_followup_dev20.run import save_json, sha256_file

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/sota_20261121/event_detector_memory"
ARM_ORDER = ("dual_16_16", "carry_previous", "event_corrected_previous")


def _load(name: str) -> dict[str, Any]:
    return json.loads((DOC / name).read_text(encoding="utf-8"))


def _arm_row(name: str, value: dict[str, Any], objects: int) -> str:
    mae = value["errors"]["calibrated_mae"]
    false = value["persistent_false_tracks"]
    ci = mae["ci95_seconds"]
    return (
        f"| {name} | {value['localized']}/{objects} | {value['valid_ttc']} | "
        f"{mae['point_seconds']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | "
        f"{false['episodes']} / {false['maximum_episode_ticks']} / "
        f"{false['never_matched_track_ids']} | "
        f"{false['unmatched_emissions_per_tick']:.3f} |"
    )


def _comparison_line(label: str, value: dict[str, Any]) -> str:
    loc, valid = value["localization"], value["valid_ttc"]
    paired = valid["paired_mae"]
    ci = paired["delta_mae_ci95_seconds"]
    return (
        f"- {label}: localización común/gana/pierde "
        f"{loc['common']}/{loc['gained']}/{loc['lost']}; TTC válido "
        f"{valid['common']}/{valid['gained']}/{valid['lost']}; "
        f"ΔMAE {paired['delta_mae_seconds']:+.3f} s "
        f"(IC95 [{ci[0]:.3f}, {ci[1]:.3f}])."
    )


def build() -> None:
    """Join full-precision sources and emit a concise rounded Markdown report."""
    timed = _load("TIMING_RESULTS_226.json")
    timed264 = _load("TIMING264_RESULTS.json")
    temporal = _load("RESULTS_264.json")
    cache226 = _load("RESULTS_226.json")
    direct264 = _load("DIRECT_264.json")
    historical = json.loads(
        (DOC.parent / "hybrid_latency/COMBINED_EVENT_FULL_COVERAGE.json").read_text(
            encoding="utf-8"
        )
    )
    measurement_path = DOC / "TIMING_MEASUREMENT.json"
    measurement = json.loads(measurement_path.read_text(encoding="utf-8"))
    measurement264_path = DOC / "TIMING264_MEASUREMENT.json"
    measurement264 = json.loads(measurement264_path.read_text(encoding="utf-8"))
    timing_manifest_path = DOC / "TIMING_MANIFEST.json"
    timing_manifest = json.loads(timing_manifest_path.read_text(encoding="utf-8"))
    aggregate = {
        "schema": "phase_ttc_event_detector_memory_aggregate_v1",
        "status": "complete_exposed_development_no_selection",
        "primary_panel226_exact_timed_emitter": timed,
        "replication_panel264_own_paired_control": temporal,
        "supplemental_panel264_exact_timed_emitter": timed264,
        "panel226_cache_sensitivity_not_primary": cache226,
        "event_corrected_previous_vs_carry_previous_panel264": direct264,
        "historical_exact_emitter_baseline": historical,
        "decision": {
            "memory_improves_coverage_on_both_panels": True,
            "analytic_correction_beats_simple_carry": False,
            "reason": (
                "simple carry retains at least as much TTC coverage as correction; "
                "all common-support delta-MAE confidence intervals cross zero"
            ),
        },
        "lineage": {
            "base_git_commit_at_offline_predictions": (
                "7ca5b497858cd3ecb06afb8c5b12b53dabd78cb3"
            ),
            "git_commit_at_timing_runs": timing_manifest["git_head_at_runs"],
            "timing_manifest_sha256": sha256_file(timing_manifest_path),
            "timing_measurement_sha256": sha256_file(measurement_path),
            "timing_seal_sha256": sha256_file(DOC / "TIMING_MEASUREMENT.seal.json"),
            "timing_results_sha256": sha256_file(DOC / "TIMING_RESULTS_226.json"),
            "timing264_measurement_sha256": sha256_file(measurement264_path),
            "timing264_seal_sha256": sha256_file(
                DOC / "TIMING264_MEASUREMENT.seal.json"
            ),
            "timing264_results_sha256": sha256_file(DOC / "TIMING264_RESULTS.json"),
            "offline_results_226_sha256": sha256_file(DOC / "RESULTS_226.json"),
            "offline_results_264_sha256": sha256_file(DOC / "RESULTS_264.json"),
            "prediction_226_sha256": sha256_file(
                ROOT
                / "artifacts/sota_20261121/event_detector_memory/panel226_blind/"
                "predictions.json"
            ),
            "prediction_264_sha256": sha256_file(
                ROOT
                / "artifacts/sota_20261121/event_detector_memory/panel264_blind/"
                "predictions.json"
            ),
            "environment": measurement["environment"],
            "environment264": measurement264["environment"],
        },
        "claim_boundary": "dev20 only; no Test12, reserved data, or cloud",
    }
    save_json(DOC / "RESULTS.json", aggregate)

    timed_arms, temporal_arms = timed["arms"], temporal["arms"]
    timed_direct = timed["event_corrected_previous_vs_carry_previous"]
    temporal_direct = {
        "localization": direct264["localization"],
        "valid_ttc": direct264["valid_ttc"],
    }
    lines = [
        "# Memoria causal del detector · resultado final",
        "",
        "Los tres brazos usan pesos, tracker, cabeza, calibración y presupuesto 32 "
        "idénticos. Ambos paneles se predijeron y sellaron antes de abrir referencias.",
        "",
        "## Panel 226 · emisor local exacto cronometrado",
        "",
        "| Brazo | Localizados | TTC válido | MAE s [IC95 secuencia] | "
        "Episodios / máx ticks / IDs nunca match | Sin match/tick |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines.extend(_arm_row(name, timed_arms[name], 226) for name in ARM_ORDER)
    lines += ["", "Comparaciones pareadas:", ""]
    for name, value in timed["comparisons_vs_dual_16_16"].items():
        lines.append(_comparison_line(f"`{name}` vs dual", value))
    lines.append(_comparison_line("corrección vs arrastre", timed_direct))
    lines += [
        "",
        "## Panel 264 · segundo clip, control emparejado propio",
        "",
        "| Brazo | Localizados | TTC válido | MAE s [IC95 secuencia] | "
        "Episodios / máx ticks / IDs nunca match | Sin match/tick |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines.extend(_arm_row(name, temporal_arms[name], 264) for name in ARM_ORDER)
    lines += ["", "Comparaciones pareadas:", ""]
    for name, value in temporal["comparisons_vs_dual_16_16"].items():
        lines.append(_comparison_line(f"`{name}` vs dual", value))
    lines.append(_comparison_line("corrección vs arrastre", temporal_direct))

    lines += [
        "",
        "### Suplemento online exacto del panel 264",
        "",
        "Este productor live se puntuó por separado; comparte implementación con el "
        "control offline, pero no se asume identidad numérica de propuestas.",
        "",
        "| Brazo | Localizados | TTC válido | MAE s [IC95 secuencia] | "
        "p95 RAM→JSON ms [IC95 secuencia] |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARM_ORDER:
        value = timed264["arms"][arm]
        mae = value["errors"]["calibrated_mae"]
        latency = timed264["latency"][arm]
        latency_ci = latency["cluster_bootstrap_p95_ci"][
            "inputs_ready_to_emission_ms"
        ]
        lines.append(
            f"| {arm} | {value['localized']}/264 | {value['valid_ttc']} | "
            f"{mae['point_seconds']:.3f} [{mae['ci95_seconds'][0]:.3f}, "
            f"{mae['ci95_seconds'][1]:.3f}] | "
            f"{latency['inputs_ready_to_emission_ms']['p95']:.3f} "
            f"[{latency_ci['low']:.3f}, {latency_ci['high']:.3f}] |"
        )
    lines += ["", "Comparaciones live pareadas:", ""]
    for label, value in timed264["comparisons"].items():
        lines.append(_comparison_line(f"`{label}`", value))
    lines += [
        "",
        "Los tres p95 puntuales RAM→JSON quedan por debajo de 20 ms. El IC95 por "
        "secuencia alcanza 21,770 ms para dual y 21,769 ms para corrección; sólo el "
        "arrastre queda completamente por debajo de 20 ms en esta réplica.",
    ]

    across = measurement["summary"]["across_replicates"]
    lines += [
        "",
        "## Latencia online local · tres réplicas",
        "",
        "| Brazo | p95 RAM→JSON por réplica (ms) | mediana p95 | "
        "p95 archivo→JSON por réplica (ms) | mediana p95 |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in ARM_ORDER:
        ready = across[arm]["inputs_ready_to_emission_ms"]
        archive = across[arm]["archive_to_emission_ms"]
        ready_points = ", ".join(f"{value:.3f}" for value in ready["p95_points"])
        archive_points = ", ".join(f"{value:.3f}" for value in archive["p95_points"])
        lines.append(
            f"| {arm} | {ready_points} | {ready['median_p95']:.3f} | "
            f"{archive_points} | {archive['median_p95']:.3f} |"
        )
    lines += [
        "",
        "Las tres réplicas conservaron emisiones exactamente iguales. El dual coincide "
        "exactamente con el emisor local congelado en 5.110 emisiones. Los percentiles "
        "son tiempos completos por tick; no son sumas de fases.",
    ]

    lines += [
        "",
        "## Diferencia de productor en 226",
        "",
        f"El emisor GPU local exacto histórico da {historical['localized']}/226 "
        f"localizados, {historical['with_ttc']} TTC y MAE "
        f"{historical['errors']['calibrated_mae']['point_seconds']:.3f} s. El replay "
        f"offline de caché da {cache226['arms']['dual_16_16']['localized']}/226, "
        f"{cache226['arms']['dual_16_16']['valid_ttc']} TTC y MAE "
        f"{cache226['arms']['dual_16_16']['errors']['calibrated_mae']['point_seconds']:.3f} s. "
        "La tabla primaria usa la salida exacta cronometrada; el replay queda como "
        "sensibilidad de archivo/GPU. Comparten implementación y funciones, pero no "
        "son numéricamente el mismo emisor de propuestas (grafo live frente a "
        "JSON/caché) y por eso se puntuaron por separado.",
        "",
        "## Decisión",
        "",
        "La memoria de un tick aumenta cobertura en ambos clips, pero la corrección "
        "analítica de centro/tamaño no supera al arrastre simple: retiene menos TTC y "
        "ningún IC95 de ΔMAE común separa cero. No se selecciona un nuevo modelo con "
        "dev20 expuesto.",
        "",
        "Las pistas 'sin match' carecen de correspondencia con anotaciones TTC a IoU "
        "0,5; no demuestran por sí solas objetos inexistentes porque el GT puede ser "
        "incompleto. Los JSON conservan precisión completa.",
        "",
    ]
    (DOC / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    build()
