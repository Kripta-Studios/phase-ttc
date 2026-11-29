# Reproducción local

Desde la raíz del repositorio, en el HEAD base
`7ca5b497858cd3ecb06afb8c5b12b53dabd78cb3`, con el worktree de este ensayo:

```powershell
.venv\Scripts\python -m operational.event_detector_memory.run predict `
  --panel 226 --cache E:\PHASE_TTC_EVENT226\panel `
  --out artifacts\sota_20261121\event_detector_memory\panel226_blind --device cpu

.venv\Scripts\python -m operational.event_detector_memory.run predict `
  --panel 264 --cache E:\PHASE_TTC_EVENT226_TEMPORAL_AUG `
  --out artifacts\sota_20261121\event_detector_memory\panel264_blind --device cpu
```

Ambos comandos anteriores se completaron y sellaron antes de ejecutar cualquiera
de los scorers siguientes:

```powershell
.venv\Scripts\python -m operational.event_detector_memory.run score `
  --panel 226 --cache E:\PHASE_TTC_EVENT226\panel `
  --out artifacts\sota_20261121\event_detector_memory\panel226_blind `
  --garl E:\GarlTTC_dataset --report docs\sota_20261121\event_detector_memory

.venv\Scripts\python -m operational.event_detector_memory.run score `
  --panel 264 --cache E:\PHASE_TTC_EVENT226_TEMPORAL_AUG `
  --out artifacts\sota_20261121\event_detector_memory\panel264_blind `
  --garl E:\GarlTTC_dataset --report docs\sota_20261121\event_detector_memory
```

El contraste directo corrección contra arrastre se generó después de verificar los
sellos mediante `operational.event_detector_memory.direct_compare`. Los resultados
JSON retienen toda la precisión; los informes redondean sólo para lectura.

Validación:

```powershell
.venv\Scripts\ruff check operational/event_detector_memory `
  tests/unit/test_event_detector_memory.py
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
.venv\Scripts\python -m pytest tests/unit/test_event_detector_memory.py -q
```

Resultado registrado: Ruff limpio y 4 tests aprobados. No se usó cloud, Test12 ni
ninguna reserva.
