# WP7 · Control técnico del detector aprendido congelado

Estado: preregistrado antes de puntuar. Este control es descriptivo sobre desarrollo
históricamente expuesto; no es OOF32 y no abre el bloque reservado.

## Población y exclusiones

- Se reutiliza exactamente el calendario causal del piloto archivado en
  `docs/sota_20261121/per_object_events/predictions.json`: 12 secuencias, 16 instantes
  por secuencia, ocho de historia y ocho puntuados (96 consultas puntuadas).
- Las doce secuencias pertenecen a `development_sequence_ids` de WP7 y ninguna pertenece
  a `sealed_sequence_ids`.
- Se excluye cualquier secuencia que el checkpoint hubiera visto en entrenamiento o
  selección: `qGsgzl4Q8B`, `nRcwUlHyAd`, `JaGC4Q9pgU`, `2Y46OkK3ff`. Ninguna de ellas
  aparece en el calendario de doce; por tanto el subconjunto común son las doce completas.
- Que estas doce sean no vistas por este checkpoint no las convierte en una cohorte nueva:
  sus etiquetas ya fueron abiertas por el piloto y por controles históricos.

## Productor congelado

- Checkpoint MonoDGP:
  `output/portable_experiments/pilot256_seed7_velocity_v1/checkpoint.pt`, SHA-256
  `dc0ce304ad1c8a791ef66395be85b09f22526bc11a834472dcb18ce16384e338`.
- Inferencia label-free mediante el runner hermano `scripts/infer_monodgp_eap.py`, carga
  estricta de pesos, RGB completo y calibración pública; no se pasan targets ni rutas de
  anotaciones.
- Resolución de inferencia 640x384, dos warmups, un proceso. El productor requiere CUDA;
  no se reentrena ni se ajusta con este calendario.
- Cada cuboide predicho se proyecta determinísticamente al plano de eventos con `K_event`
  y `T_event_ego`. Se descartan proyecciones inválidas. Se ordena por confianza descendente,
  con desempate por geometría serializada, y se conservan como máximo 32 regiones por
  instante.

## Contrato causal y métricas

- El tracker causal, su admisibilidad de fase y las dos cabezas TTC congeladas son los mismos
  del piloto y del control de movimiento. Cada instante consume solo su caja actual y la
  historia anterior de la misma secuencia.
- Se puntúan cobertura espacial a IoU 0,5 e IoU 0,3 y, para asociaciones válidas, cobertura
  TTC y MAE de `GEO_LEARNED` y `GEO_ROBUST_AUG_CS`.
- Se compara exactamente el mismo subconjunto con el piloto archivado y el control de
  movimiento. Presupuesto: máximo 32 propuestas por consulta para los tres brazos.
- Las diferencias de cobertura se acompañan de bootstrap pareado por secuencia, 10.000
  réplicas, semilla 20261128. No hay gate confirmatorio: es un control técnico descriptivo.

## Sello antes de etiquetas

Antes de invocar el cargador de referencias se verifican y registran: bytes de predicciones,
este protocolo, código del adaptador/runner, configuración, checkpoint, runner de inferencia,
manifest de tokens, calendario archivado, IDs de población, calibraciones y miembros RGB.
Cualquier discrepancia aborta antes de abrir etiquetas. El informe debe conservar tiempos,
VRAM y hashes reales, y no puede afirmar OOF32 ni extrapolar al bloque de ocho reservado.
