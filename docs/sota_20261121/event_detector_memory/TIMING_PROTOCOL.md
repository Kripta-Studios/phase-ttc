# Protocolo sellado · latencia online de memoria causal

La medición usa exactamente los pesos, el `ScalarCostTracker`, `TRACKER_CONFIG`, la
cabeza `GEO_LEARNED`, la calibración isotónica y las funciones de selección de
`operational/event_detector_memory/selection.py` empleadas por el ensayo de scoring.
No se abren referencias durante inferencia.

Se miden los tres brazos sobre el calendario dev20 completo: 20 secuencias, ocho
ticks de calentamiento y ocho ticks medidos por secuencia (160 observaciones por
brazo y réplica). Cada brazo se ejecuta en una pasada cronológica independiente. Se
hacen tres réplicas con orden latino para desacoplar brazo y estado térmico:

1. `dual_16_16`, `carry_previous`, `event_corrected_previous`;
2. `carry_previous`, `event_corrected_previous`, `dual_16_16`;
3. `event_corrected_previous`, `dual_16_16`, `carry_previous`.

La frontera primaria empieza con el paquete causal ya en RAM e incluye raster,
transferencia, dos redes, selección propia del brazo, tracker, cabeza TTC y
serialización JSON. La frontera de archivo añade la lectura HDF5. El wall clock es
`time.perf_counter_ns`; las regiones CUDA sincronizan antes y después. Los p95 son
observaciones completas por tick y no sumas de percentiles de etapas.

Se preservan las 160 filas crudas por brazo y réplica. Cada p95 lleva bootstrap de
10.000 remuestreos por secuencia (semilla 7). Entre réplicas se publican los tres
p95, su mediana y rango; no se mezclan los 480 ticks como independientes. Las
emisiones de la primera réplica se sellan como salida exacta del emisor cronometrado
y las otras dos deben ser idénticas. Sólo después del sello se permite scoring a
IoU 0,5 mediante `_matched_predictions`.

La ejecución es local, sin cloud, sin entrenamiento y sin datos reservados/Test12.
