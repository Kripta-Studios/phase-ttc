# WP7 · Réplica congelada de asociación en las 20 secuencias de desarrollo restantes

## Pregunta

¿Se replica, fuera de las doce secuencias del piloto pero todavía dentro de TRAIN40 expuesto,
el aumento de cobertura TTC observado al sustituir la asociación original por el seguimiento
causal persistente, manteniendo detector, propuestas, cajas y cabezas TTC idénticos?

## Población fijada sin etiquetas

La población son exactamente los 20 IDs de `development_sequence_ids` de
`docs/sota_20261121/detector/PARTITION.json` que no están en `pilot_sequence_ids`. Los ocho IDs
de `sealed_sequence_ids` quedan excluidos y no se consulta su disponibilidad. Por secuencia se
elige un clip de 16 instantes consecutivos separados 100 ms usando únicamente
`sequence_id`, `timestamp_us`, `frame_timestamps_us` y `event_windows_us` del índice público.
La elección usa `numpy.random.default_rng(20261129)` sobre IDs ordenados y los inicios válidos
ordenados. Los primeros ocho instantes son historia y los ocho últimos se puntúan.

Este panel sigue siendo desarrollo histórico de TRAIN40. No es OOF, validación externa ni abre
el bloque reservado.

Cuatro de los 20 IDs (`2Y46OkK3ff`, `JaGC4Q9pgU`, `nRcwUlHyAd`, `qGsgzl4Q8B`) fueron usados
por el checkpoint detector para entrenamiento o selección. Se incluyen porque el estimando es el
cambio de asociación sobre cajas congeladas, no la generalización del detector; el resultado no
puede interpretarse como rendimiento detector fuera de muestra.

## Productor y asociaciones congelados

- MonoDGP `pilot256_seed7_velocity_v1`, checkpoint SHA-256
  `dc0ce304ad1c8a791ef66395be85b09f22526bc11a834472dcb18ce16384e338`.
- Inferencia RGB label-free 640×384, FP32, dos warmups, mismo código portátil verificado.
- Proyección de cuboides y ranking `score_desc_then_serialized_geometry`, máximo 32 regiones.
- Control: `CausalMultiObjectTracker` original, sin cambios de constantes.
- Réplica: `PersistentCausalTracker` y constantes exactas de `track_followup/DESIGN.md`.
- Las dos asociaciones consumen el mismo multiconjunto de cajas medidas en cada instante. No se
  propagan cajas predichas.
- Cabezas congeladas `GEO_LEARNED` y `GEO_ROBUST_AUG_CS`; misma ventana de eventos y misma regla
  de admisibilidad PHASE que en el piloto.

## Métricas y regla de réplica

Se puntúa emparejamiento uno a uno por IoU 0,5 y 0,3. Se reportan objetos, instantes,
propuestas, localizados, TTC emitidos, MAE, switches, soporte común/nuevo/perdido y sus MAE.
Los intervalos se obtienen con bootstrap de 10.000 réplicas, semilla 20261129 y secuencia como
unidad: diferencia de cobertura TTC, MAE marginal de cada brazo y diferencia pareada de MAE en
soporte común.

La réplica primaria a IoU 0,5 exige, para ambas cabezas:

1. cajas, denominadores y localización idénticos entre asociaciones;
2. delta puntual de cobertura TTC positivo y límite inferior del IC95 pareado `>= 0`;
3. MAE en soporte común no inferior por más de 0,5 s.

No se exige repetir el umbral absoluto `37/165`, específico del denominador del piloto. Todos
los resultados, incluidos fallos, se conservan.

## Orden de integridad

El protocolo, diseño, código, calendario, tokens, inferencia, checkpoint, configuraciones y
predicciones de ambas asociaciones se sellan antes de abrir `annotations/train.parquet` o los
campos de cajas/TTC de referencia. El scorer verifica el sello antes de invocar el cargador de
referencias. Una interrupción local solo permite reusar informes de inferencia de secuencia cuyo
hash y población de tokens se vuelvan a verificar.
