# WP6 focalizado — tolerancia de GEO_LEARNED a la escala de caja

## Veredicto

`GEO_LEARNED` tolera errores sistemáticos grandes de escala, pero es muy sensible a la inestabilidad entre fotogramas. Una escala constante ×2 sigue siendo utilizable (75.29 MiD), mientras que 5 % de ruido independiente ya deja de serlo (136.79 MiD).

La menor IoU media medida que aún es utilizable con escala constante es 0.250. Para ruido por fotograma, solo el 2 % fue utilizable (IoU media 0.970); el 5 % falló pese a conservar IoU media 0.926. WP7 debe priorizar estabilidad y suavizado temporal; WP8 debe adelantar el reentrenamiento con ruido de caja.

## Alcance y procedencia

Desarrollo sobre 88,744 consultas de TRAIN40 y 40 secuencias; cinco cabezas OOF congeladas, semilla 7. No se usó FCWD ni Test12, y no se leyó ninguna etiqueta privada. Protocolo SHA-256 `1d79c7880e922b69c92910a46f346ca9011434eb4c8cee94e39de8e8b768be44`.

Los pesos proceden exclusivamente de `operational/matched_outer/run/fold*/box_head_seed7.state.pt`. El control reprodujo sus NPZ colocados con diferencia máxima 0.00000000 s y la geometría original con diferencia máxima 0.000000000000.

Corrección de procedencia: el primer intento preparaba un reajuste al no haberse localizado todavía los estados sellados. Se abortó antes de medir; un proceso hijo residual fue detenido y sus cuatro estados parciales se aislaron en `artifacts/sota_20261121/box_tolerance/aborted_refit_quarantine/`. Ninguno es leído por el runner ni aparece en los hashes de pesos de `RESULTS.json`.

## Resultados

Menor es mejor. `utilizable` significa Overall MiD ≤ 93,7. IC 95 %: 10.000 remuestreos de secuencias completas.

| Familia | Nivel | IoU media | IoU mediana | Overall MiD [IC 95 %] | MAE s | Error rel. | Utilizable |
|---|---:|---:|---:|---:|---:|---:|:---:|
| escala constante | ×0.5 | 0.250 | 0.250 | 61.40 [59.29, 63.62] | 3.18 | 0.55 | sí |
| escala constante | ×0.7 | 0.490 | 0.490 | 60.51 [58.46, 62.72] | 3.04 | 0.53 | sí |
| control | sin perturbación | 1.000 | 1.000 | 46.20 [44.24, 47.98] | 2.23 | 0.36 | sí |
| escala constante | ×1.5 | 0.468 | 0.444 | 59.74 [57.24, 62.42] | 2.64 | 0.48 | sí |
| escala constante | ×2.0 | 0.282 | 0.250 | 75.29 [71.72, 79.19] | 3.26 | 0.64 | sí |
| escala constante | ×3.0 | 0.145 | 0.131 | 96.89 [92.54, 101.25] | 4.94 | 0.97 | no |
| ruido/fotograma | σ=2 % | 0.970 | 0.974 | 76.40 [73.94, 78.97] | 3.92 | 0.65 | sí |
| ruido/fotograma | σ=5 % | 0.926 | 0.936 | 136.79 [132.47, 141.03] | 7.48 | 1.26 | no |
| ruido/fotograma | σ=10 % | 0.861 | 0.877 | 242.57 [234.53, 250.32] | 8.91 | 1.60 | no |
| ruido/fotograma | σ=20 % | 0.752 | 0.770 | 446.92 [431.42, 461.74] | 8.55 | 1.63 | no |

## Lectura

El control es 46.20 MiD. La escala constante ×0,5 (IoU 0.25) y ×2 conservan margen bajo 93,7. ×3 es el primer nivel constante medido que cruza la regla. En cambio, el ruido por fotograma cruza entre 2 % y 5 %, aun cuando la IoU de la caja actual permanece alta. Esto es coherente con la hipótesis previa de sensibilidad a una pendiente temporal ruidosa, pero no demuestra el mecanismo.

La regla de utilizable se aplica a la estimación puntual: ×3 da 96,89, pero su IC [92,54, 101,25] incluye 93,7. Además, el IoU es el de la última caja causal por consulta; el recorte al sensor puede hacer variar entre fotogramas el factor de escala efectivo, incluso en la familia constante.

No se interpola un umbral exacto entre niveles ni se generaliza fuera de TRAIN40. El experimento cubre solo escala y `GEO_LEARNED`; faltan las demás familias y cabezas del WP6 completo.

## Reproducción

```powershell
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
python -m operational.box_tolerance.run --train-data $env:PHASE_TTC_GARLTTC_DATASET/data/train.parquet
python -m operational.box_tolerance.report
```

Tiempo de la medición: 1191.9 s. Curvas: `CURVES.csv`; resultados completos: `RESULTS.json`.
