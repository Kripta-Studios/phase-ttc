# Probe del materializador rotatorio real

**Estado técnico:** `PASS`.

Este probe invocó directamente `scripts.materialize_garlttc_rotating_cache._materialize_records`; el probe anterior basado en `operational.matched_outer.io_probe` no validaba ese entry point.

- Filas reales: 2 (1 train, 1 outer-0).
- Shard: 1148304 bytes, SHA-256 `eace7d83134358847699fbd67089de56a8a800f90d19f8590559ed0dfadc2d3f`.
- Config SHA-256: `7f823075e5e5dfb513369ea18efc73cb109a2ca770d859a553981d03f0e509cb`.
- Split SHA-256: `c7ad0410bff84c9be7a1d7efe8751f18ddd9dacf131adfea0efb7144e7829a99`.
- Protocolo SHA-256: `c5a6260e033760909834dcc32ffe3bbefda480087c640f4fc8198c1785a76508`.
- Identidades únicas: 2/2.
- CPU, un trabajador, sin GPU, entrenamiento ni evaluación de precisión.

## Reproducción

PowerShell, desde la raíz del repositorio:

```powershell
$env:CUDA_VISIBLE_DEVICES = ''
$env:PYTHONPATH = "<repo>;<repo>\src;<repo>\artifacts\post_v18_transfer_20261017\runtime_deps"
& $env:PHASE_TTC_TORCH_PYTHON -m operational.outer_comparator_preflight.real_materializer_probe `
  --eap-root $env:PHASE_TTC_EAP_ROOT `
  --garlttc-root $env:PHASE_TTC_GARLTTC_DATASET `
  --protocol docs\sota_20261121\matched_outer\PROTOCOL.json `
  --output-dir (Join-Path $env:PHASE_TTC_WP1_SCRATCH 'real_materializer_probe') `
  --outer-fold 0
```

`PHASE_TTC_TORCH_PYTHON` debe señalar al Python funcional con PyTorch; `PHASE_TTC_WP1_SCRATCH` debe estar en un único volumen con reserva.

## Límite

La guarda `validate_rotation_key` existe, pero aún no está conectada a un consumidor. Este shard crudo no tiene checkpoint productor ni clave completa y no es una caché de entrenamiento reutilizable. `training_ready=false`.
