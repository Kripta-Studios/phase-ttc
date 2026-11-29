# Scale Consistency Implementation Plan

> Implementación nativa, TDD y sin escrituras Git.

**Goal:** Ejecutar el protocolo preregistrado dev32 sin tocar reserva/test.

**Architecture:** Lectura Parquet filtrada; extracción causal pura NumPy; rama DIRECT
OOF sklearn; rama inversa robusta y gate fijo; evaluación oficial y bootstrap por
secuencia.

**Spec:** `docs/sota_20261121/scale_consistency/PROTOCOL.md`

## Global Constraints

- Solo `operational/scale_consistency`, `tests/unit/test_scale_consistency*` y
  `docs/sota_20261121/scale_consistency`.
- Filtro dev32 debe aplicarse en la llamada `read_parquet`, antes de labels/contenido.
- Nada de reserva, FCWD, Test12, nube o GPU.
- WP6 conserva jerarquía primaria; WP3 es exploratorio.

### Task 1: lectura y geometría causal

- Escribir tests RED de exclusión de IDs, causalidad, repetición de frame y jitter
  determinista compartido.
- Implementar `data.py` y `features.py`; verificar GREEN.

### Task 2: ajuste inverso y gate

- Escribir tests RED con expansión/recesión sintéticas, outlier, clipping, fallback y
  límites exactos de `q`.
- Implementar `inverse.py`; verificar GREEN.

### Task 3: OOF directo y scoring

- Escribir tests RED de folds disjuntos, exclusión de secuencia, cuatro contrastes,
  Bonferroni y cobertura total.
- Implementar `experiment.py` y `metrics.py`; verificar GREEN.

### Task 4: ejecución y reporte

- Sellar SHA de protocolo/código, ejecutar clean+jitter semillas 7/13/21.
- Si pasan los cuatro gates, ejecutar seed 37 sin cambios.
- Guardar `PREDICTIONS.npz`, `RESULTS.json`, `REPORT.md`, hashes y pruebas focalizadas.
