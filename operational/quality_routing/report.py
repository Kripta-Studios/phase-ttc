"""Render the paired synthetic and observed-noise experiment reports."""

import json
from pathlib import Path


def main() -> None:
    docs = Path("docs/sota_20261121/quality_routing")
    synthetic = json.loads((docs / "RESULTS.json").read_text())
    detector = json.loads((docs / "DETECTOR_RESULTS.json").read_text())
    lines = [
        "# Selección de estimador según la calidad del seguimiento",
        "",
        "Un clasificador estima la probabilidad de ruido a partir de diez medidas de la "
        "historia de cajas. Esa probabilidad pondera las salidas del modelo limpio y del "
        "modelo entrenado con ruido. La inferencia solo recibe geometría observada.",
        "",
        "| Cajas de desarrollo | MiD control | MiD combinado | Diferencia [IC 95 %] | MAE "
        "control / combinado (s) | Peso medio del modelo robusto |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, condition in synthetic["conditions"].items():
        a, b = (condition["arms"][k] for k in ("control", "routed"))
        p = condition["paired"]
        label = {"clean": "Limpias", "eval_jitter": "Ruido de escala 5 %"}[name]
        lines.append(
            f"| {label} | {a['overall_MiD']:.2f} | {b['overall_MiD']:.2f} | "
            f"{p['point']:+.2f} [{p['ci95_low']:+.2f}, {p['ci95_high']:+.2f}] | "
            f"{a['mae']:.2f} / {b['mae']:.2f} | {condition['mean_robust_weight']:.1%} |"
        )
    lo, hi = detector["ci95"]
    lines += [
        "",
        f"El seguimiento con detecciones RGB reales produjo {detector['common_ttc']} "
        "estimaciones comparables "
        f"entre {detector['references']} observaciones. El error pasó de "
        f"{detector['control_mae_s']:.2f} a "
        f"{detector['routed_mae_s']:.2f} s. La diferencia fue {detector['delta_mae_s']:+.2f} s "
        f"(IC 95 % [{lo:+.2f}, {hi:+.2f}]), con peso medio robusto de "
        f"{detector['mean_robust_weight']:.1%}.",
        "",
        "El criterio sintético admite hasta tres puntos de deterioro limpio. La mejora bajo "
        "perturbación artificial convivió con una pérdida de precisión bajo ruido real. Se "
        "conserva el control para detecciones reales. Los pliegues se excluyeron por "
        "secuencia y el remuestreo fue por secuencia completa. Ambos estudios usan "
        "población de desarrollo previamente expuesta.",
        "",
        "[Protocolo sintético](PROTOCOL.md) · [Resultados sintéticos](RESULTS.json) · "
        "[Protocolo con detector](DETECTOR_PROTOCOL.md) · [Resultado con "
        "detector](DETECTOR_RESULTS.json)",
    ]
    (docs / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
