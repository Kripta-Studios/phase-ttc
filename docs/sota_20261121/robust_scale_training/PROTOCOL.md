# Protocolo congelado — entrenamiento robusto a jitter de escala

Estado: `FROZEN_BEFORE_METRICS_OR_MODEL_FIT` (2026-11-29).

## Pregunta e hipótesis

En las 32 secuencias de desarrollo de `detector/PARTITION.json`, ¿una cabeza
`GEO_LEARNED` entrenada con una mezcla fija 50 % cajas limpias + 50 % cajas con jitter
independiente de escala CV=5 % mejora su robustez frente a una cabeza de control entrenada
con exposición equivalente 100 % limpia?

Hipótesis primaria conjunta: en predicción OOF pareada, la cabeza robusta debe (i) tener el
extremo superior del IC 95 % de su delta Overall MiD limpio como máximo en +3,00 puntos,
(ii) tener el extremo superior del IC 95 % de su delta bajo jitter 5 % como máximo en
-20,00 puntos, y (iii) tener el extremo inferior del IC 95 % del delta de cobertura en cero
o más, tanto en limpio como en jitter. Los tres gates deben cumplirse. No se cambiará receta,
jitter, semillas, folds ni endpoint tras observar métricas.

## Población y exclusión previa

- Fuente de identidad única: `docs/sota_20261121/detector/PARTITION.json`.
- Desarrollo: exactamente sus 32 `development_sequence_ids`.
- Reserva: exactamente sus 8 `sealed_sequence_ids`; deben ser disjuntas y se excluyen en el
  predicado Parquet antes de cargar cajas, targets o cualquier contenido.
- El runner aborta si los IDs cargados no son exactamente los 32 de desarrollo o si aparece
  un ID reservado. No se abre ningún medio, anotación, target ni métrica de reserva.
- Las 32 secuencias ya fueron expuestas históricamente; esto es desarrollo interno, no un
  test independiente ni evidencia de generalización externa.

## Diseño OOF y entrenamiento

- Cinco folds prefijados: intersección de cada `fold_0..fold_4` de
  `matched_outer/PROTOCOL.json` con las 32 secuencias de desarrollo. Cada secuencia se evalúa
  una vez con una cabeza que excluye toda esa secuencia.
- Tres semillas de inicialización y minibatches prefijadas: 7, 13 y 21. Un único fit por
  brazo/fold/semilla, sin selección de checkpoint; endpoint fijo de la receta publicada
  `scaled_updates(2*N_train)`. La predicción de cada brazo es la media de sus tres semillas.
- Control limpio: cada fila de entrenamiento se duplica como limpia para igualar exposición,
  número de updates, targets y minibatch IDs con el brazo robusto.
- Robusto: primera copia limpia; segunda copia perturbada con jitter lognormal independiente
  por frame físico, CV=0,05, media de escala 1, semilla de entrenamiento `2026112901`.
- Ambos miembros se ajustan apilados con inicialización idéntica, los mismos IDs de minibatch,
  AdamW, clipping y schedule de `operational.phase_geometry.heads`; solo difiere la geometría
  de la segunda copia.
- No se abre la caché TRAIN40 `train_inputs.npz`, porque contiene filas reservadas. Tras el
  predicado Parquet que admite exclusivamente las 32 secuencias development, el runner
  construye una caché geométrica development-only con geometría limpia, jitter de training y
  jitter de evaluación, ligada por `sample_token`; la reutiliza en reanudaciones solo si
  coinciden hashes de partición, protocolo, fuentes y tokens.

## Evaluación y estadística

- Dos condiciones sobre exactamente las mismas filas OOF: cajas limpias y jitter 5 % con
  semilla independiente `2026112902`. Los dos brazos reciben exactamente el mismo tensor de
  jitter de evaluación y el target TTC nunca cambia.
- Cuatro predicciones: control/robusta × limpio/jitter. No hay ajuste ni selección usando
  evaluación.
- Métrica: Overall MiD oficial, con pesos c/s/l/n = 0,5/0,3/0,1/0,1.
- Contrastes pareados por fila: robusta menos control. Bootstrap de 10.000 réplicas,
  remuestreando secuencias completas, semilla `2026112903`; se reportan IC percentil 95 %.
- Cobertura: porcentaje con TTC finito, `|TTC| >= 0,1` y MiD definido. Se calcula IC 95 %
  pareado por bootstrap de secuencia para `coverage_robust - coverage_control`.
- Decisión confirmatoria interna solo si `upper95(delta_clean) <= +3`,
  `upper95(delta_jitter) <= -20` y `lower95(delta_coverage) >= 0` en ambas condiciones.
  No se aplica corrección de multiplicidad: no hay selección entre hipótesis y la única
  decisión es la intersección conjuntiva de componentes con IC válidos. Aun si pasa, se
  denomina follow-up OOF preregistrado de desarrollo, no confirmación independiente, porque
  estas 32 secuencias ya informaron la hipótesis y los umbrales. Una confirmación externa
  requerirá nuevas secuencias o un dataset no usado, sin tocar WP7.

## Controles y reproducibilidad

- Control histórico descriptivo, no decisorio: resultados de la cabeza congelada en
  `box_tolerance/FOLLOWUP_RESULTS.json`, evaluados sobre las mismas 32 secuencias pero con
  historia de entrenamiento distinta.
- Se guardan predicciones por fila, estados por fold/brazo, hashes, pérdidas finales, updates,
  folds, seeds, cobertura, métricas e IC.
- CPU solamente; `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` y Torch 1.
- Queda prohibido abrir las ocho secuencias reservadas y usar sus métricas para cualquier fin.
