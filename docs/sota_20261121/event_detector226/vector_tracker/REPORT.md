# Tracker persistente: costes vectorizados en CPU

## Resultado principal

En los 320 frames de `E:/PHASE_TTC_EVENT226/smoke/proposals.json` (20 secuencias, 16 frames
por secuencia y 32 detecciones por frame), el tracker vectorizado conserva IDs, orden,
transiciones de ciclo de vida y demás salidas no numéricas. La máxima diferencia absoluta de
coste de asociación frente al original es `1,11e-16`.

Medición aislada con BLAS/OpenMP limitados a un hilo:

| Implementación | p50 ms/frame | p95 ms/frame | media ms/frame |
|---|---:|---:|---:|
| Original (`PersistentCausalTracker`) | 88,945 | 122,734 | 82,056 |
| Coste scalar optimizado | 13,296 | 30,058 | 15,335 |
| Coste vectorizado | 3,653 | 8,607 | 4,199 |

El vectorizado mejora p95 **14,26×** frente al original y **3,49×** frente al scalar. El scalar
no era suficientemente rápido para este smoke denso: todavía dejaba unos 30 ms p95 únicamente
en tracking.

Los datos completos están en [BENCHMARK.json](BENCHMARK.json). El archivo de propuestas tiene
SHA-256 `cafe9cc792d2bf6914226843a9b612d58178c8e798138b109e85155de66bbb59`.

## Predictor opt-in

Tras congelar `vector_tracker.py` con SHA-256
`4cb43d949f7228f4abe9670dd942bfcbbecef5ec9f716a8e7e19e35c886e4927`, se añadió una subclase
separada que evita los arrays temporales de `_predict`. En una comparación pareada posterior de
los mismos 320 frames:

| Implementación | p50 ms/frame | p95 ms/frame | media ms/frame |
|---|---:|---:|---:|
| Vector congelado | 2,523 | 4,087 | 2,715 |
| Vector + predictor rápido | 1,795 | 2,409 | 1,666 |

El predictor opt-in aporta **1,70×** en p95. Conserva exactamente todas las salidas no
numéricas e IDs; la diferencia máxima de coste es `2,22e-16`. La diferencia de nivel absoluto
respecto a la primera ejecución muestra sensibilidad normal a carga/calentamiento del host; la
comparación del predictor usa ambos brazos consecutivos en la misma ejecución. Véase
[FAST_PREDICT_BENCHMARK.json](FAST_PREDICT_BENCHMARK.json).

No se modificaron resultados S7 ni se usó GPU.

La versión exacta cronometrada se conserva en el commit local 65aca3a6. Se corrigió después el nombre de un atributo del comando de comparación de implementaciones. El cambio afecta exclusivamente al informe de paridad.
