# Protocolo · límite inferior RGB batched

Este ensayo se ejecuta sólo si el replay end-to-end integrado no libera a tiempo su
contrato/slot. No sustituye una medición end-to-end.

Se usan los cinco checkpoints OOF reales de `natural_concordance_fold{0..4}_256`.
Para cada fold se toma un tick real de 32 cajas carry del calendario 226 y las dos
exposiciones RGB causales fijadas por `live_emitter`. El crop es el `crop_uint8`
exacto y produce `[32,2,3,128,128]`. A5 y C2F se llaman una vez por batch en GPU;
PAIR_R permanece en CPU, como en el bridge. No se usan cachés de features o
predicciones RGB.

Una réplica acotada recorre los cinco folds. Usa un tick fuente real por fold y hace
cuatro iteraciones cronometradas sobre cada tick después de ocho warm-ups. Se
preservan 20 llamadas, no 20 ticks fuente únicos. Cada observación
usa `perf_counter_ns` y `torch.cuda.synchronize()` al final. Se reportan por separado:

1. tensor RGB float32 en RAM → salida PAIR;
2. dos frames uint8 en RAM → 64 crops exactos → salida PAIR;
3. tiempo de crop diagnóstico.

Quedan fuera detector, selección carry, tracker, `_emit` GEO_LEARNED, contexto
temporal, geometría, heads, concordancia y JSON. Por tanto cualquier p95 es sólo un
límite inferior de la ruta integrada y no autoriza afirmar p95 end-to-end <20 ms.
Cada fila se escribe y fuerza a disco desde el primer tick; un corte deja sólo un
diagnóstico parcial no sellado.

