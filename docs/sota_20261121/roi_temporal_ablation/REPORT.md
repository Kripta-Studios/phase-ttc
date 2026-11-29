# Ablación temporal intra-ROI de eventos · dev32

Resultado cerrado: **la señal temporal propuesta no ayuda**. En el subconjunto
prerregistrado de 2.048 consultas (64 por cada una de las 32 secuencias de desarrollo),
la expansión estimada con timestamps reales queda por detrás tanto del control con tiempos
permutados como de la rama apagada.

| Brazo | Overall MiD ↓ | Mean row MiD ↓ | MAE (s) ↓ | Fallos |
|---|---:|---:|---:|---:|
| REAL_TIMES | 112,101 | 116,209 | 6,025 | 0 % |
| PERMUTED_TIMES | **109,611** | 114,227 | **5,409** | 0 % |
| BRANCH_OFF | 109,869 | **113,802** | 5,468 | 0 % |

Los contrastes pareados remuestreando secuencias completas también son negativos:

- real − permutado: Δ MiD **+2,490**, IC95 **[+0,231, +4,644]**;
  Δ MAE **+0,616 s**;
- real − apagado: Δ MiD **+2,231**, IC95 **[+0,542, +3,883]**;
  Δ MAE **+0,556 s**.

Un delta positivo empeora. Por secuencia, REAL_TIMES mejora el MAE en sólo 10/32 casos
frente a PERMUTED_TIMES y 12/32 frente a BRANCH_OFF; mejora mean-row-MiD en 12/32 y
14/32, respectivamente. El detalle completo solicitado de MiD y MAE por secuencia está en
`artifacts/sota_20261121/roi_temporal_ablation/results/PER_SEQUENCE.csv` y está ligado por
SHA-256 en `RESULTS.json`.

## Integridad del pase

- La receta se congeló antes de abrir targets, ajustar o puntuar; SHA-256
  `aaacd1e177538409d4ad64a70a712d49bbdb5f15cdd06f67a51b935fe7445b03`.
- La selección usó exclusivamente identidad y reloj: 64 tokens por secuencia mediante un
  ranking SHA-256 fijo. El sello label-free contiene exactamente 2.048 filas y cero IDs
  sellados.
- Los tres brazos usan las mismas consultas, 10 variables causales de caja, dos columnas
  reservadas para eventos, arquitectura HGB, hiperparámetros y pesos de banda.
- Se entrenaron 15 estados: tres brazos por cinco folds. Cada estado excluye todas las
  secuencias de su fold de evaluación. No hubo búsqueda, early stopping, checkpoint
  selection ni viaje de evaluación.
- Los HDF5 reales se leyeron secuencialmente en CPU con dos hilos. No se usó Runpod.
- Un primer intento de scoring falló antes de leer targets por el dtype de los vectores de
  identidad del NPZ. El reintento sólo habilitó la lectura autenticada de esos dos vectores;
  no cambió consultas, features ni receta.

## Qué mide y qué no

La estadística divide los últimos 100 ms de eventos dentro de la caja causal actual, calcula
la dispersión radial normalizada en cada mitad y usa la pendiente logarítmica como expansión.
El brazo permutado conserva x, y, polaridad, ROI y el multiconjunto de timestamps, pero rompe
su asociación temporal. Las 2.048 consultas fueron válidas en real y permutado.

Este resultado no demuestra que los eventos carezcan de información TTC. Rechaza esta
combinación concreta de estadístico escalar, ROI fijo, ventana de 100 ms, HGB y muestreo
reducido. El ROI anotado puede recortar crecimiento en los bordes; la dispersión mezcla
movimiento, textura, ego-moción y hot pixels; no se compensó flujo global; sólo hay una
permutación por consulta; y dev32 ya está históricamente expuesto. No se abrió Test12 ni la
reserva de ocho secuencias, por lo que no hay afirmación de generalización externa.

## Artefactos

- `PROTOCOL.json`: prerregistro.
- `RESULTS.json`: resumen documental y hashes.
- `artifacts/sota_20261121/roi_temporal_ablation/prepared/INPUT_SEAL.json`: sello anterior a
  targets.
- `artifacts/sota_20261121/roi_temporal_ablation/results/RESULTS.json`: resultado completo,
  incluidos los 15 recibos de ajuste.
- `artifacts/sota_20261121/roi_temporal_ablation/results/PREDICTIONS.npz`: predicción OOF por
  consulta.
- `artifacts/sota_20261121/roi_temporal_ablation/results/PER_SEQUENCE.csv`: MiD y MAE por
  secuencia y brazo.
- `artifacts/sota_20261121/roi_temporal_ablation/results/OUTER_MODELS.joblib`: estados
  aprendidos por fold.
