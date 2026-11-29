# Reproducción

La ejecución usa únicamente el caché causal ya materializado y la GPU local. No se creó
ninguna reserva remota.

```powershell
.venv\Scripts\python -m pytest tests/unit/test_event_detector_aug.py -q
.venv\Scripts\ruff check operational/event_detector_aug tests/unit/test_event_detector_aug.py
.venv\Scripts\python -m operational.event_detector_aug.train `
  --cache E:\PHASE_TTC_EVENT226 `
  --out artifacts\sota_20261121\event_detector_aug `
  --device cuda
```

El entrenamiento genera `model.pt`, `proposals.json` y `training.json`; la última época
se usa obligatoriamente. El replay se sella antes de abrir referencias:

```powershell
.venv\Scripts\python -m operational.event_detector_aug.evaluate predict `
  --eap E:\eAP_dataset `
  --out artifacts\sota_20261121\event_detector_aug\evaluation

.venv\Scripts\python -m operational.event_detector_aug.evaluate score `
  --garl E:\GarlTTC_dataset `
  --out artifacts\sota_20261121\event_detector_aug\evaluation `
  --report-dir docs\sota_20261121\event_detector_aug
```

`predict` no abre Garl ni referencias; `seal.json` registra `references_opened: false` y
liga protocolo, runner, candidato, control congelado, calendario e inferencias MonoDGP.
`score` verifica el hash de predicciones y exige exactamente 160 ticks y 226 objetos.

La ejecución registrada duró 308 s para 30 épocas en una RTX 5070 Ti Laptop. La pérdida
IoU media pasó de 0,623 en la primera época a 0,279 en la última. Estas pérdidas describen
optimización sobre piloto12, no rendimiento en dev20.

## Réplica temporal

El segundo clip usa el calendario ya fijado, sin volver a seleccionar instantes:

```powershell
.venv\Scripts\python -m operational.event_detector_aug.temporal prepare `
  --eap E:\eAP_dataset `
  --cache E:\PHASE_TTC_EVENT226_TEMPORAL_AUG `
  --out artifacts\sota_20261121\event_detector_aug\temporal

.venv\Scripts\python -m operational.event_detector_aug.temporal predict `
  --cache E:\PHASE_TTC_EVENT226_TEMPORAL_AUG `
  --out artifacts\sota_20261121\event_detector_aug\temporal_exact `
  --device cpu

.venv\Scripts\python -m operational.event_detector_aug.temporal score `
  --cache E:\PHASE_TTC_EVENT226_TEMPORAL_AUG `
  --out artifacts\sota_20261121\event_detector_aug\temporal_exact `
  --garl E:\GarlTTC_dataset `
  --report-dir docs\sota_20261121\event_detector_aug
```

La extracción de 320 rasters tardó 43,55 s. En la réplica exacta, sobre el caché, las dos
redes CPU tardaron 8,04 s en total y tracker+cabeza 13,08 s. Son sumas instrumentadas por
secuencia para esta réplica offline, no una medición de servicio continuo ni de latencia
por frame aislada.

La ejecución anterior en `artifacts/sota_20261121/event_detector_aug/temporal` se
preserva como variante NMS y no como réplica exacta. `LINEAGE.json` liga cada ejecución
a su protocolo y fuente byte-exactos, sello, predicciones y resultados.
