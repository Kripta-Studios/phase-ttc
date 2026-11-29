# Estado del timing RGB batched integrado

## Conclusión

No existe una medición fiable de latencia end-to-end para
carry + concordancia. El p95 RAM→JSON integrado y el cumplimiento de 20 ms quedan
**desconocidos**. No se publica ni se infiere un p95 a partir de cachés, tiempos por
objeto, etapas parciales o sumas de percentiles.

## Intentos

1. Se preparó un runner de límite inferior con cinco checkpoints OOF reales, un
   tick fuente real de 32 ROI por fold, crop `crop_uint8` exacto, A5+C2F en una
   llamada GPU por productor y PAIR_R batched en CPU. El primer intento detectó un
   defecto antes de producir salida: el índice singleton `PAIR[0]` colapsaba el
   batch; se corrigió para conservar `PAIR[B]` y validar 32 filas.
2. La campaña inicialmente configurada como 3×160 llamadas se detuvo por orden del
   coordinador después de no producir progreso durable durante más de 15 minutos.
   Se priorizó el slot GPU para las predicciones blind del bridge. No generó un
   JSON de resultados ni un sello.
3. El mini-replay acotado a 20 llamadas sobre cinco ticks fuente coincidió con el
   reinicio del emisor `live_bridge` v4. Falló antes de la primera fila por fallo de
   asignación de memoria/CUDA. El progreso vacío de cero bytes se eliminó y queda
   excluido de agregados, evidencia y snapshot.

Ninguno de estos intentos es puntuable. No se vuelve a usar GPU en este cierre.

## Hallazgo de implementación transferido al bridge

El emisor ya calculaba A5, C2F, PAIR, contexto, geometría, head, boost y
concordancia por batch de tick. Sin embargo, el bucle posterior de serialización
reconstruía y volvía a ejecutar contexto→concordancia para cada una de las 32
emisiones. Se comunicó a `live_bridge` que debe reutilizar
`state_batch`, `design_batch`, `control_batch`, `boost_batch`,
`activated_batch` y `candidate_batch`, conservando dentro del bucle sólo las
validaciones, actualización de historia y serialización. Esto elimina miles de
inferencias singleton sin alterar la incidencia ni los pesos.

## Runner futuro aislado

El runner importable es
`operational/integrated_carry_concordance/rgb_batched_lower_bound.py`.
Su protocolo está en `RGB_BATCHED_TIMING_PROTOCOL.md`. La ejecución futura requiere
GPU exclusiva y produce progreso JSONL con `flush` + `fsync` desde la primera fila:

```powershell
.venv\Scripts\python.exe -m operational.integrated_carry_concordance.rgb_batched_lower_bound
```

La población configurada es deliberadamente pequeña: cinco ticks fuente únicos,
uno por fold, cuatro iteraciones cronometradas por tick y 20 llamadas totales. El
resultado seguiría siendo sólo un límite inferior de crop + A5 + C2F + PAIR;
excluye detector, carry, tracker, `_emit`, contexto, heads, concordancia y JSON.

## Verificaciones y lineage

- Preflight de fuentes: cinco folds resueltos, cada uno con batch real
  `[32,2,3,128,128]`.
- Ruff: PASS.
- `py_compile`: PASS.
- Import/CLI `--help`: sin mutaciones ni ejecución del benchmark.
- `git diff --check`: PASS.
- Runner SHA-256:
  `476dcffbdf75cf65137a6048a30fb1c1f04ce14ae159e1bb372807d85f8c84a2`.
- Protocolo SHA-256:
  `3bd18b5d44f00458b651b9e74aa9c0775eb8610fd21401e33c7f3667a68b7fd7`.
- Checkpoints fold 0..4:
  `591857c5aaf93422f575aa0af61da5eb64bd2e41ed79b42b8444df1224cd3162`,
  `886417d91b1861fae183e5a35c8f2f28d136569701fc5f0b9c0b525bae1ee91e`,
  `b2c5b1726e99a861fc44ab8d50168c4ace12ad9c598c0677c5a1496fe5cd41a6`,
  `a3a5eac62d7e24f99e52c55d372e654db6659294eba7e633cfad3194e851074e`,
  `230fec5f5b2d6d0a8370517707fece6d44bb0c50a912c7b032cf34573d2f9cdf`.
- Git HEAD observado al cierre:
  `f98915883a4c24799e73c23e7e26d3dc1e8eabab`.

Los hashes del runner y protocolo deben recalcularse si esos archivos cambian antes
de una ejecución futura; los valores anteriores documentan este cierre sin datos.
