# Clean TTC boost implementation plan

**Goal:** Ejecutar un contraste OOF caja-con-caja, congelado y regenerable, sobre 32 secuencias.

**Architecture:** Un módulo carga el NPZ causal sellado y sólo los historiales de cajas de los
IDs de desarrollo. Para cada fold reajusta control y boosting con sus filas train-only, y evalúa
ambos en limpio y jitter 5 %. Un generador sella resultados e informe.

**Tech Stack:** Python 3.11, NumPy, pandas/pyarrow, scikit-learn, PyTorch CPU, pytest.

**Spec:** `docs/sota_20261121/clean_ttc_boost/PROTOCOL.json`

## Tareas

1. Probar primero la validación fail-closed de protocolo, población y pesos train-only.
2. Implementar ensamblaje de geometría limpia/jitter y partición por grupos.
3. Probar y ejecutar ambos estimadores con predicciones TTC firmadas y cobertura completa.
4. Calcular MiD, invalids e intervalo pareado por secuencia; generar recibo e informe.
5. Ejecutar tests focales, Ruff, Pyright y comprobaciones de hashes.

No se realizan commits ni se abren filas selladas.
