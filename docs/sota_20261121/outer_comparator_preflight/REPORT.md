# Preflight de la comparación exterior

**Estado:** `TECHNICAL_SHARD_ADMISSIBLE`.

Este chequeo es de solo lectura: no abrió medios ni etiquetas, no sondeó GPU y no inició entrenamiento.

## Recursos

| Variable | Configurada | Existe |
|---|---:|---:|
| `PHASE_TTC_GARLTTC_DATASET` | true | true |
| `PHASE_TTC_GARLTTC_BENCHMARK` | true | true |
| `PHASE_TTC_EAP_ROOT` | true | true |

## Almacenamiento

- Decisión: `READY_ROTATING`.
- Modo admisible: `rotating`.
- Volumen único: `D:`; no se suma espacio de volúmenes distintos.
- Necesidad: 0.15 GiB; libre observado: 30.62 GiB; reserva: 10.00 GiB.

## Bloqueos y siguiente paso

- `ninguno`
- Solo se admite un shard técnico acotado. Falta un consumidor rotatorio con salida verificada y una clave completa ligada a config, split y productor.

La rotación completa continúa requiriendo ventana GPU dedicada y medición de una época real por productor; este preflight no concede esa autorización.

## Reproducción

```powershell
.venv\Scripts\python.exe -m operational.outer_comparator_preflight.preflight `
  --scratch-root $env:PHASE_TTC_WP1_SCRATCH `
  --materializer scripts\materialize_garlttc_rotating_cache.py `
  --output-dir docs\sota_20261121\outer_comparator_preflight
```

El comando exacto del shard que ejercita `_materialize_records` está en `REAL_MATERIALIZER_REPORT.md`; usa raíces por variable de entorno y no contiene rutas privadas.
