# Estimador de caja con señales invariantes · resultado

Gate preregistrado: **NO PASA**. Medición exploratoria OOF sobre dev32; no es holdout.

| Condición | Brazo | Overall MiD | MAE (s) | Invalids |
|---|---|---:|---:|---:|
| clean | clean_control | 44.9006 | 1.6399 | 0 |
| clean | mixed_control | 46.8718 | 1.9322 | 0 |
| clean | mixed_invariant | 46.3472 | 2.3122 | 0 |
| eval_jitter | clean_control | 123.7746 | 4.0426 | 0 |
| eval_jitter | mixed_control | 98.7518 | 4.0171 | 0 |
| eval_jitter | mixed_invariant | 78.4560 | 4.2364 | 0 |

| Condición | Ablation | Δ MiD | IC 95 % por secuencia |
|---|---|---:|---:|
| clean | vs clean | 1.4466 | [-0.3273, 3.2749] |
| clean | vs mixed | -0.5246 | [-2.2534, 1.2652] |
| eval_jitter | vs clean | -45.3185 | [-48.0195, -42.7225] |
| eval_jitter | vs mixed | -20.2958 | [-22.3735, -18.2501] |

Las cajas jitter se reconstruyeron con las semillas publicadas y el recorte xyxy original. Las señales de centro/aspecto se calcularon después del recorte, por lo que no se asumió invariancia en bordes.
Las ocho secuencias reservadas no se materializaron ni puntuaron.
