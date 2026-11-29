# Selección de estimador según la calidad del seguimiento

Un clasificador estima la probabilidad de ruido a partir de diez medidas de la historia de cajas. Esa probabilidad pondera las salidas del modelo limpio y del modelo entrenado con ruido. La inferencia solo recibe geometría observada.

| Cajas de desarrollo | MiD control | MiD combinado | Diferencia [IC 95 %] | MAE control / combinado (s) | Peso medio del modelo robusto |
|---|---:|---:|---:|---:|---:|
| Limpias | 45.07 | 46.18 | +1.11 [+0.52, +1.70] | 1.96 / 2.21 | 9.9% |
| Ruido de escala 5 % | 135.37 | 106.58 | -28.79 [-31.15, -26.26] | 6.83 / 6.38 | 90.0% |

El seguimiento con detecciones RGB reales produjo 72 estimaciones comparables entre 165 observaciones. El error pasó de 6.88 a 7.66 s. La diferencia fue +0.78 s (IC 95 % [+0.15, +1.54]), con peso medio robusto de 60.9%.

El criterio sintético admite hasta tres puntos de deterioro limpio. La mejora bajo perturbación artificial convivió con una pérdida de precisión bajo ruido real. Se conserva el control para detecciones reales. Los pliegues se excluyeron por secuencia y el remuestreo fue por secuencia completa. Ambos estudios usan población de desarrollo previamente expuesta.

[Protocolo sintético](PROTOCOL.md) · [Resultados sintéticos](RESULTS.json) · [Protocolo con detector](DETECTOR_PROTOCOL.md) · [Resultado con detector](DETECTOR_RESULTS.json)
