# Auditoría de reutilización de cachés TRAIN40

## Veredicto

El caché de eventos permite ingreso filtrado por pliegue antes de abrir NPZ: 88744 filas y 40 secuencias. No basta para ejecutar el productor E_A5 fijado porque no existe un recibo teacher por rol exterior.

El caché RGB no cubre una rotación exterior: solo están preparados los tensores del rol histórico P (24/40 secuencias). QUERY_INDEX cubre 40, pero sus filas H/V son metadata, no observaciones RGB preparadas.

Existe una fuente teacher TRAIN40 verificada, pero no una vista vinculada al pliegue exterior; su loader y runner actuales están fijados a la rotación histórica.

No se lanzó entrenamiento GPU: hacerlo omitiría componentes del objetivo fijado o reutilizaría una partición histórica incompatible.

## Evidencia

- Event manifests: 2774; inventario `da545155a0ee968f72e836c34093c2bfb3367f89d2b03f11032990c14da29cef`.
- Outer-0 excluido antes de leer NPZ: 16432 filas; train: 72312.
- Prueba real: 2 filas, sin leer `target_ttc`.
- RGB roles: {"H": 18422, "P": 53890, "V": 16432}; preparado: P.
- DINO disponible según metadata: 0 filas.
- Teacher histórico: 88744 filas/40 secuencias; manifiesto `646d5569671e9d8af9b21c84c12a55584be675ccfc77dc5e996ccea6fb8d38de`; targets no leídos.

Los arrays `events`, `rgb_uint8`, cajas y motion son observaciones raw-derived; no se trataron como descriptores de productores entrenados.

## Reproducción

```powershell
.venv\Scripts\python.exe -m operational.outer_comparator_preflight.cache_reuse_audit `
  --event-root $env:PHASE_TTC_EVENT_INPUT_CACHE `
  --rgb-root $env:PHASE_TTC_RGB_PORT_ROOT `
  --teacher-manifest $env:PHASE_TTC_TEACHER_MANIFEST `
  --protocol docs\sota_20261121\matched_outer\PROTOCOL.json `
  --output-dir docs\sota_20261121\outer_comparator_preflight
```
