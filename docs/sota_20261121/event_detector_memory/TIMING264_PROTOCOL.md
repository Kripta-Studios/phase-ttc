# Protocolo sellado · réplica online del calendario 264

Réplica adicional, separada del ensayo 226 ya sellado. Usa el calendario congelado
`track_followup_dev20_temporal/tokens.json`: 20 secuencias, ocho ticks de warm-up y
ocho medidos (160 por brazo). Ejecuta una pasada independiente de cada brazo en el
orden `dual_16_16`, `carry_previous`, `event_corrected_previous`, con las mismas
funciones, pesos, `ScalarCostTracker`, cabeza y calibración que el scoring offline.

La frontera primaria es paquete causal en RAM hasta JSON TTC; la frontera secundaria
añade lectura HDF5. Se usa `perf_counter_ns`, sincronización CUDA antes/después y se
preservan las filas crudas. Esta réplica descriptiva no sustituye las tres réplicas
contrabalanceadas del panel 226. Referencias sólo se abren después del sello.

