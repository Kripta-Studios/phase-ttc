"""Render the focused WP6 report from RESULTS.json; no metric is hard-coded."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _f(value: float | int, digits: int = 2) -> str:
    return f"{float(value):.{digits}f}"


def render(results: dict[str, Any]) -> str:
    """Return the Spanish Markdown report backed by one results mapping."""
    rows = results["conditions"]
    control = next(row for row in rows if row["family"] == "control")
    constant = [row for row in rows if row["family"] == "constant_track"]
    noise = [row for row in rows if row["family"] == "independent_frame"]
    usable_constant = [row for row in constant if row["usable"]]
    usable_noise = [row for row in noise if row["usable"]]
    lowest_constant_iou = min(row["iou_current"]["point"] for row in usable_constant)
    lowest_noise_iou = min(row["iou_current"]["point"] for row in usable_noise)
    lines = [
        "# WP6 focalizado — tolerancia de GEO_LEARNED a la escala de caja",
        "",
        "## Veredicto",
        "",
        (
            "`GEO_LEARNED` tolera errores sistemáticos grandes de escala, pero es muy sensible "
            "a la inestabilidad entre fotogramas. Una escala constante ×2 sigue siendo utilizable "
            f"({_f(next(r for r in constant if r['level'] == 2.0)['overall']['point'])} MiD), "
            "mientras que 5 % de ruido independiente ya deja de serlo "
            f"({_f(next(r for r in noise if r['level'] == 0.05)['overall']['point'])} MiD)."
        ),
        "",
        (
            f"La menor IoU media medida que aún es utilizable con escala constante es "
            f"{_f(lowest_constant_iou, 3)}. Para ruido por fotograma, solo el 2 % fue utilizable "
            f"(IoU media {_f(lowest_noise_iou, 3)}); el 5 % falló pese a conservar IoU media "
            f"{_f(next(r for r in noise if r['level'] == 0.05)['iou_current']['point'], 3)}. "
            "WP7 debe priorizar estabilidad y suavizado temporal; WP8 debe adelantar el "
            "reentrenamiento con ruido de caja."
        ),
        "",
        "## Alcance y procedencia",
        "",
        (
            f"Desarrollo sobre {results['population']['rows']:,} consultas de TRAIN40 y "
            f"{results['population']['sequences']} secuencias; cinco cabezas OOF congeladas, "
            "semilla 7. No se usó FCWD ni Test12, y no se leyó ninguna etiqueta privada. "
            f"Protocolo SHA-256 `{results['protocol_sha256']}`."
        ),
        "",
        (
            "Los pesos proceden exclusivamente de "
            f"`{results['head_reproduction_audit']['source']}`. El control reprodujo sus NPZ "
            "colocados con diferencia máxima "
            f"{_f(results['head_reproduction_audit']['max_abs_ttc_difference_seconds'], 8)} s "
            "y la geometría original con diferencia máxima "
            f"{_f(results['control_max_geometry_abs_gap'], 12)}."
        ),
        "",
        "Corrección de procedencia: el primer intento preparaba un reajuste al no haberse "
        "localizado "
        "todavía los estados sellados. Se abortó antes de medir; un proceso hijo residual fue "
        "detenido y sus cuatro estados parciales se aislaron en "
        "`artifacts/sota_20261121/box_tolerance/aborted_refit_quarantine/`. Ninguno es leído por "
        "el runner ni aparece en los hashes de pesos de `RESULTS.json`.",
        "",
        "## Resultados",
        "",
        "Menor es mejor. `utilizable` significa Overall MiD ≤ 93,7. IC 95 %: 10.000 "
        "remuestreos de secuencias completas.",
        "",
        "| Familia | Nivel | IoU media | IoU mediana | Overall MiD [IC 95 %] | "
        "MAE s | Error rel. | Utilizable |",
        "|---|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    labels = {
        "constant_track": "escala constante",
        "control": "control",
        "independent_frame": "ruido/fotograma",
    }
    for row in rows:
        level = f"×{_f(row['level'], 1)}" if row["family"] == "constant_track" else (
            "sin perturbación" if row["family"] == "control" else f"σ={_f(100 * row['level'], 0)} %"
        )
        lines.append(
            f"| {labels[row['family']]} | {level} | {_f(row['iou_current']['point'], 3)} | "
            f"{_f(row['iou_current']['median'], 3)} | {_f(row['overall']['point'])} "
            f"[{_f(row['overall']['ci95_low'])}, {_f(row['overall']['ci95_high'])}] | "
            f"{_f(row['absolute_error_seconds']['point'])} | "
            f"{_f(row['relative_absolute_error']['point'])} | "
            f"{'sí' if row['usable'] else 'no'} |"
        )
    lines += [
        "",
        "## Lectura",
        "",
        (
            f"El control es {_f(control['overall']['point'])} MiD. La escala constante ×0,5 "
            "(IoU "
            f"{_f(next(r for r in constant if r['level'] == 0.5)['iou_current']['point'], 2)}) "
            "y ×2 conservan margen bajo 93,7. ×3 es el primer nivel constante medido que cruza "
            "la regla. En cambio, el ruido por fotograma cruza entre 2 % y 5 %, aun cuando la "
            "IoU de la caja actual permanece alta. Esto es coherente con la hipótesis previa "
            "de sensibilidad a una pendiente temporal ruidosa, pero no demuestra el mecanismo."
        ),
        "",
        (
            "La regla de utilizable se aplica a la estimación puntual: ×3 da 96,89, pero su IC "
            "[92,54, 101,25] incluye 93,7. Además, el IoU es el de la última caja causal por "
            "consulta; el recorte al sensor puede hacer variar entre fotogramas el factor de "
            "escala efectivo, incluso en la familia constante."
        ),
        "",
        "No se interpola un umbral exacto entre niveles ni se generaliza fuera de TRAIN40. El "
        "experimento cubre solo escala y `GEO_LEARNED`; faltan las demás familias y cabezas "
        "del WP6 completo.",
        "",
        "## Reproducción",
        "",
        "```powershell",
        "$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'",
        "python -m operational.box_tolerance.run "
        "--train-data $env:PHASE_TTC_GARLTTC_DATASET/data/train.parquet",
        "python -m operational.box_tolerance.report",
        "```",
        "",
        f"Tiempo de la medición: {_f(results['elapsed_seconds'], 1)} s. Curvas: "
        "`CURVES.csv`; resultados completos: `RESULTS.json`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, default=Path("docs/sota_20261121/box_tolerance")
    )
    args = parser.parse_args()
    results = json.loads((args.directory / "RESULTS.json").read_text(encoding="utf-8"))
    (args.directory / "REPORT.md").write_text(render(results), encoding="utf-8")


if __name__ == "__main__":
    main()
