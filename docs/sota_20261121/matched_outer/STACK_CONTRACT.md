# Contrato operativo del apilado exterior

Estado: implementación y pruebas con fixture; **no es un resultado del benchmark**. En esta
ejecución no se consumieron tablas OOF reales ni etiquetas exteriores.

## Entrada de generación (por fold exterior y semilla)

`operational/matched_outer/stack.py generate` exige exactamente cuatro pares
`NPZ + manifest JSON` interiores y un par de refit exterior. Cada NPZ usa el esquema
`matched_outer_stack_table_v1` y contiene, en orden:

- identidad: `physical_query_id`, `official_alias`, `sequence_id`,
  `query_timestamp_us`;
- entrada ya materializada para la cabeza común: `features [N,D]`, `anchor [N]` y
  `width_base [N,2]`;
- solo en las cuatro tablas interiores: `target_ttc [N]`.

El manifest liga la tabla al hash del protocolo congelado, fold exterior, partición interior
o `refit`, semilla, componente productor, SHA-256 del peso productor, modalidad, presupuesto
temporal, secuencias de entrenamiento/evaluación, SHA-256 de identidad ordenada, SHA-256 del
NPZ y clave de caché. La clave se vuelve a calcular con
`(protocol, outer_fold, inner_fold_or_refit, seed, producer_weight_sha256, modality,
history_budget_ms)`.

Antes de ajustar la cabeza se comprueba que:

- ninguna tabla interior ni su productor ha visto el fold exterior;
- las cuatro validaciones interiores son disjuntas y cubren exactamente el train exterior;
- cada productor interior se entrenó en `outer_train - inner_validation`;
- el refit se entrenó exactamente en todo el train exterior y emite solo el fold retenido;
- identidades, joins, orden, shapes, finitud, componente y ancho de features son coherentes;
- el NPZ de refit no contiene `target_ttc`.

La salida de generación es un NPZ exterior sin labels, un checkpoint de cabeza y un receipt
que liga hashes de los cinco inputs, pesos productores, peso de cabeza, identidad y predicción.
El receipt declara `outer_labels_read=false` y `score_computed=false`, e incluye obligatoriamente
`protocol_id`, hashes del protocolo y de su recibo de congelación, `seed`, `modality`,
`history_budget_ms`, `producer_component` y `arm`. Los receipts antiguos que no identifican
componente y brazo no son puntuables y deben regenerarse, no completarse a mano.

## Barrera de scoring

`score` es una ruta separada. Rechaza antes de abrir el fichero de labels cualquier conjunto
que no tenga exactamente los folds 0--4, folds duplicados, protocolos distintos, receipts no
label-free, hashes/identidades alterados o targets incrustados. Los folds se ordenan de forma
canónica y el join con labels exige coincidencia exacta y ordenada de los cuatro campos de
identidad. Solo entonces calcula métricas y bootstrap por secuencia.

Además, los cinco receipts deben ser homogéneos en semilla, modalidad, presupuesto temporal,
componente productor y brazo comparado. Cada fold debe ser no vacío y contener exactamente las
ocho secuencias retenidas que fija `PROTOCOL.json`; sus 32 secuencias de entrenamiento también
deben coincidir. En la integración real, `EVIDENCE_INDEX.json` liga el universo a 88.744
consultas físicas y cero aliases: el scorer exige ese total y aliases oficiales únicos antes de
abrir labels.

## Límites actuales

- El materializador de productores aún debe generar las cinco tablas por fold/semilla con el
  esquema anterior; este módulo no entrena ni abre los modelos productores.
- `features`, `anchor` y `width_base` deben representar la entrada común acordada para ambos
  productores. El módulo no hace alineación semántica ni imputación de features.
- Por ahora cada `physical_query_id` y `official_alias` debe ser único dentro de una tabla. Si
  el benchmark requiere varios aliases oficiales para una consulta física, deben resolverse
  en el materializador o añadirse mediante una expansión posterior explícita y comprobada.
- La prueba controlada demuestra cierre de particiones/identidad/caché y la barrera de cinco
  folds; no demuestra precisión, comparabilidad empírica ni ausencia de fallos en productores
  todavía no materializados.
