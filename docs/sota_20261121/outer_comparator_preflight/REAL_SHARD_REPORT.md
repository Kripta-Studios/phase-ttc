# Evidencia del shard real acotado

**Estado:** `PASS`.

Se materializaron dos filas de medios públicos en CPU: una de entrenamiento y una del bloque exterior 0. No se entrenó, no se usó GPU y no se calculó precisión.

- Filas: 2 (1 train, 1 exterior).
- Exclusión por secuencia: `True`.
- Identidades únicas: 2/2.
- SHA-256 de identidades: `522515092fb0aca70312265b77b84fd4764b04ea94c5aac13bd71ba2547d492d`.
- SHA-256 del shard: `dee8fe32e1d2ea3c0a286e3d6c28bdbd02f06ca8aecf96e3055c482bc43f5a5d`.
- Volumen scratch: `D:`.
- RSS pico: 1.22 GiB; VRAM pico: 0.
- Secuencias oficiales presentes: 40/40.

El shard contiene etiquetas necesarias para la futura caché de entrenamiento, pero la auditoría no leyó valores de target ni produjo métricas.
Este PASS es exclusivamente del shard técnico: no autoriza entrenamiento ni la rotación completa.

## Qué falta

- Crear manifiestos por `outer_fold` e `inner_fold_or_refit` ligados al hash del protocolo y del productor.
- Implementar el consumidor rotatorio que entrene y confirme cada shard antes de eliminarlo.
- Medir una época GPU dedicada por productor antes de autorizar la rotación completa.
- Completar productores PHASE y Garl por pliegue y verificar sus listas de secuencias vistas/excluidas.
