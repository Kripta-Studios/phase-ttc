# Exclusiones de evidencia

`artifacts/sota_20261121/event_detector_memory/panel226/` fue el primer pase blind
local. Se produjo antes de añadir la puerta de propuestas degeneradas y antes de
ligar por SHA-256 los 20 NPZ al sello. No se abrieron referencias con ese pase. Su
sello quedó invalidado al cambiar `selection.py` y queda excluido de resultados y
del snapshot de evidencia.

Los artefactos offline autorizados son exclusivamente:

- `artifacts/sota_20261121/event_detector_memory/panel226_blind/`;
- `artifacts/sota_20261121/event_detector_memory/panel264_blind/`.

La salida online autorizada se identifica por separado como
`TIMING_MEASUREMENT.json` y su sello, una vez completada.
