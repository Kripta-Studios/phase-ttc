# Progreso R_A5 outer-0 / inner-valid fold-1

- Inicio del proceso: `2026-11-28T15:46:10+01:00`.
- Fin forzado tras auditoría de paridad: `2026-11-28T16:03:45+01:00`.
- Progreso confirmado por stdout: 600 / 1.685 actualizaciones; 19.200 / 53.890 ejemplos.
- Procesos: un launcher PowerShell, un shim `.venv` y un único hijo Python real.
- Fuente abierta por el entrenamiento: solo rol P.
- H/V, targets de validación/exterior y métricas de precisión: no leídos.
- GPU asignada: ~4,7 GiB; utilización irregular por E/S de shards.

El `wall_seconds` del receipt empieza justo antes del bucle de entrenamiento. Incluye el
arranque frío de los primeros shards/cachés dentro del bucle, pero excluye imports,
lectura de metadata, construcción de la fuente, creación del modelo y asignación inicial
de GPU. Para coste integral se debe usar inicio de proceso → fin de proceso, que se añadirá
al informe final.

El intento no completó la época y no produjo checkpoint ni receipt de éxito. La auditoría
offline detectó que el orden de filas y los límites de optimizer coincidían, pero la
reducción de loss no: el histórico usa `EffectiveSource/effective_loss`, con reducción por
conteos de soporte entre partes T2/T3. El runner de este intento ponderaba totals de
microbatch por tamaño. Se detuvo para no presentar su coste como época histórica exacta.
