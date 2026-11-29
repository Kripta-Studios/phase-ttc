# Reproducción

Desde la raíz del repositorio, con los datos públicos eAP y los artefactos
restaurados en las rutas documentadas por `latency20` y `event_detector226`:

```powershell
.\.venv\Scripts\python.exe -m operational.hybrid_latency.run `
  --eap E:\eAP_dataset `
  --raster-library E:\PHASE_TTC_EVENT226\raster_omp.dll `
  --sequences 1 --warmup 8 --frames 8 `
  --profile frozen_fp32 `
  --output docs\sota_20261121\hybrid_latency\MEASUREMENT.json
```

`frozen_fp32` reproduce el perfil numérico registrado por la inferencia RGB
congelada: matmul TF32 desactivado, cuDNN TF32 activado, precisión simple y
resolución 640×384. Existe `bf16_exploratory` para diagnóstico, pero no es el
brazo de equivalencia y no debe sustituir el resultado principal.

El JSON contiene tiempos por tick, percentiles completos, hashes de pesos,
calendario, propuestas, calibración, biblioteca nativa y fuentes ejecutadas,
además de los controles de propuestas y emisiones. El comando falla si no hay
CUDA o si el calendario no contiene suficientes ticks contiguos.

## Techo exploratorio de dos redes de eventos

```powershell
.\.venv\Scripts\python.exe -m operational.hybrid_latency.combined_event `
  --eap E:\eAP_dataset `
  --raster-library E:\PHASE_TTC_EVENT226\raster_omp.dll `
  --sequences 3 --warmup 8 --frames 8 `
  --output docs\sota_20261121\hybrid_latency\COMBINED_EVENT_MEASUREMENT.json
```

Este comando forma un solo ráster causal por tick y ejecuta sobre él los dos
`CenterDetector`. La combinación usa únicamente cajas predichas: top-16 del
control y hasta 16 del candidato con IoU < 0,6. Las propuestas degeneradas se
descartan mediante la misma puerta geométrica del servicio online y se cuentan
en cada fila. No abre GT ni referencias. El brazo es exploratorio porque el
panel de desarrollo ya está expuesto y fue definido como techo diagnóstico.

### Emisor completo y puntuación posterior al sello

```powershell
.\.venv\Scripts\python.exe -m operational.hybrid_latency.combined_event `
  --execution graph --sequences 20 --warmup 8 --frames 8 `
  --output docs\sota_20261121\hybrid_latency\COMBINED_EVENT_FULL_MEASUREMENT.json

.\.venv\Scripts\python.exe -m operational.hybrid_latency.score_combined_event `
  --measurement docs\sota_20261121\hybrid_latency\COMBINED_EVENT_FULL_MEASUREMENT.json `
  --seal docs\sota_20261121\hybrid_latency\COMBINED_EVENT_FULL_MEASUREMENT.seal.json `
  --garl E:\GarlTTC_dataset `
  --output docs\sota_20261121\hybrid_latency\COMBINED_EVENT_FULL_COVERAGE.json
```

El primer comando crea el JSON y su `.seal.json` con
`references_opened=false`. El scorer exige 20 secuencias, 160 ticks medidos y
ejecución graph, valida el hash y el calendario, y solo después materializa las
226 referencias.

### Optimización equivalente contra el baseline local

```powershell
.\.venv\Scripts\python.exe -m operational.hybrid_latency.combined_event `
  --execution dual_graph --vector-fusion `
  --local-baseline docs\sota_20261121\hybrid_latency\COMBINED_EVENT_FULL_MEASUREMENT.json `
  --sequences 20 --warmup 8 --frames 8 `
  --output docs\sota_20261121\hybrid_latency\COMBINED_EVENT_OPTIMIZED_MEASUREMENT.json
```

El JSON exige y registra la comparación contra las emisiones locales. En la
corrida retenida `local_baseline_parity.exact_json_equal=true` sobre los 160
ticks; por ello no fue necesario reabrir referencias ni volver a puntuar.

Para las dos repeticiones frescas se ejecutó exactamente el mismo comando,
cambiando únicamente `--output` a `COMBINED_EVENT_OPTIMIZED_REPEAT_2.json` y
`COMBINED_EVENT_OPTIMIZED_REPEAT_3.json`. No se seleccionaron ni descartaron
repeticiones. Cada ejecución creó también su sello `.seal.json`.


