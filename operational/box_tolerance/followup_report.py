"""Render the preregistered exploratory EMA follow-up from its result JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def f(value: float | int) -> str:
    return f"{float(value):.2f}"


def render(result: dict[str, Any]) -> str:
    arms = {arm["arm"]: arm for arm in result["arms"]}
    clean = result["paired_deltas_candidate_minus_control"]["clean"]
    jitter = result["paired_deltas_candidate_minus_control"]["jitter5"]
    decision = "ÉXITO" if result["decision"]["success"] else "FALLO"
    lines = [
        "# Follow-up exploratorio — EMA causal de tamaño",
        "",
        f"## Veredicto: {decision}",
        "",
        (
            "El EMA causal prefijado (α=0,35) redujo el error bajo jitter 5 %, pero no alcanzó "
            "la mejora mínima de 20 MiD y degradó gravemente el brazo limpio. No debe promoverse."
        ),
        "",
        "| Condición | Overall MiD [IC 95 %] | IoU media | MAE s |",
        "|---|---:|---:|---:|",
    ]
    labels = {
        "clean_control": "limpio, control",
        "clean_ema": "limpio, EMA",
        "jitter5_control": "jitter 5 %, control",
        "jitter5_ema": "jitter 5 %, EMA",
    }
    for name in labels:
        arm = arms[name]
        lines.append(
            f"| {labels[name]} | {f(arm['overall']['point'])} "
            f"[{f(arm['overall']['ci95_low'])}, {f(arm['overall']['ci95_high'])}] | "
            f"{f(arm['iou_current']['mean'])} | {f(arm['mae_seconds']['point'])} |"
        )
    lines += [
        "",
        "## Contrastes prerregistrados (EMA menos control)",
        "",
        f"- Limpio: {f(clean['point'])} MiD [{f(clean['ci95_low'])}, {f(clean['ci95_high'])}].",
        (
            f"- Jitter 5 %: {f(jitter['point'])} MiD "
            f"[{f(jitter['ci95_low'])}, {f(jitter['ci95_high'])}]."
        ),
        "",
        (
            "La mejora bajo jitter es estadísticamente direccional (IC completamente negativo), "
            "pero de 17,55 MiD, inferior a los 20 exigidos. En limpio la degradación es 52,46 MiD, "
            "muy por encima del máximo +3. La hipótesis conjunta falla."
        ),
        "",
        "## Alcance e integridad de la reserva",
        "",
        (
            f"Se evaluaron {result['population']['rows']:,} filas de las 32 identidades exactas "
            "de desarrollo de `detector/PARTITION.json`. Intersección con las ocho identidades "
            f"selladas: {result['sealed_overlap']}; filas o datos sellados leídos: ninguno."
        ),
        "",
        (
            "Las cabezas OOF congeladas pueden haber visto durante su ajuste histórico secuencias "
            "que ahora están selladas. Por ello este resultado solo guía ingeniería y no valida "
            "WP7/WP8 ni generalización externa. No se usó FCWD, Test12 ni GPU."
        ),
        "",
        f"Protocolo SHA-256 `{result['protocol_sha256']}`; partición SHA-256 "
        f"`{result['partition_sha256']}`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path("docs/sota_20261121/box_tolerance")
    )
    args = parser.parse_args()
    result = json.loads((args.directory / "FOLLOWUP_RESULTS.json").read_text(encoding="utf-8"))
    (args.directory / "FOLLOWUP_REPORT.md").write_text(render(result), encoding="utf-8")


if __name__ == "__main__":
    main()
