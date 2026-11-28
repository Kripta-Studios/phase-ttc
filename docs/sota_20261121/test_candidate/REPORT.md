# WP2 · Candidato fijo en pliegues de cabeza

Veredicto prerregistrado: **NO_PASA**. No se abrió Test12, no se creó ZIP y no se contactó CodaBench.

La medición es OOF sólo a nivel de cabeza: los productores RGB/evento congelados pueden haber visto las secuencias TRAIN40 evaluadas. WP1 no entregó productores exteriores consumibles, por lo que se aplicó el umbral endurecido de −3,0 MiD.

Política de semillas fijada por WP3: `MEAN_S7_S13_S21`. Candidato 39.43; comparador 40.91; Δ Overall -1.48 [-1.91, -1.05].

## Controles por banda

| Banda | Δ MiD | IC 95 % |
|---|---:|---:|
| c | -2.26 | [-3.03, -1.50] |
| s | -0.78 | [-1.15, -0.48] |
| l | +0.08 | [-0.94, +1.43] |
| n | -1.31 | [-2.31, -0.12] |

## Estratos

| Estrato | Filas | Secuencias | Δ Overall [IC 95 %] |
|---|---:|---:|---:|
| ALL | 88,744 | 40 | -1.48 [-1.91, -1.05] |
| FREE | 75,437 | 40 | -0.20 [-0.48, +0.09] |
| DIFFICULT | 13,307 | 40 | -6.16 [-7.51, -4.82] |
| TRUNC | 13,304 | 40 | -6.17 [-7.51, -4.82] |
| NOTRUNC | 75,440 | 40 | -0.20 [-0.48, +0.09] |
| SAT_REAL | 46 | 13 | +54.67 [-1.36, +88.33] |
| NOSAT | 88,698 | 40 | -1.56 [-1.98, -1.14] |
| SYN_SAT | 14,798 | 40 | -39.50 [-46.25, -32.75] |
| SYN_NOSAT | 73,942 | 40 | -6.30 [-7.58, -4.98] |

## Proyección descriptiva

**Suprimida por no comparabilidad.** El ancla pública 23,47 corresponde a S7, mientras que el comparador OOF usa la media TTC de S7/S13/S21. No se publica rango aditivo ni escalado mezclando esas políticas. No participa en la decisión.

## Integridad y límites

Cobertura exacta: True; fallos candidato/base: 1/0; secuencias con mejora: 34/40.

Las tablas proceden de `RESULTS.json`; `STRATA.csv`, `BANDS.csv`, `PER_SEQUENCE.csv`, las predicciones OOF y el manifiesto conservan la evidencia. No se afirma generalización ni estado del arte con esta medición.
