# Scale Consistency — resultado dev32

Estado: **COMPLETE_EXPLORATORY_DEV32**. Este follow-up es exploratorio; WP6 conserva la jerarquía primaria.
No se materializaron filas ni columnas de la reserva, FCWD o Test12. Sin embargo, el hash de procedencia leyó los bytes completos de ambos Parquet de train; por ello no se afirma un sellado estricto a nivel de bytes.

## Decisión preregistrada

Gate global: **PASS**. Cada contraste exige límite superior unilateral 98,75 % < 0.

| Contraste HYBRID_SC − comparador | Delta MiD | Superior 98,75 % | Pasa |
|---|---:|---:|:---:|
| direct_clean | -10.102695 | -8.511371 | sí |
| robust_clean | -8.186092 | -6.161856 | sí |
| direct_jitter | -3.381492 | -2.520837 | sí |
| robust_jitter | -8.347404 | -6.480209 | sí |

## MiD oficial

| Condición | Brazo | Overall MiD | FR (%) | MAE (s) |
|---|---|---:|---:|---:|
| clean | DIRECT | 63.847742 | 0.000 | 2.982089 |
| clean | ROBUST_HARD | 61.931140 | 0.000 | 2.353912 |
| clean | HYBRID_SC | 53.745048 | 0.000 | 2.408305 |
| jitter | DIRECT | 87.644955 | 0.000 | 4.627190 |
| jitter | ROBUST_HARD | 92.610867 | 0.000 | 4.007850 |
| jitter | HYBRID_SC | 84.263463 | 0.000 | 4.255589 |

## Cobertura y consistencia

Filas: 69448; secuencias: 32.
- clean: inversa válida 62505/69448; q medio 0.425771; q>0 en 62414 filas.
- jitter: inversa válida 63136/69448; q medio 0.251338; q>0 en 62089 filas.

Sensibilidad seed 37: **PASS**.

## Alcance de la evidencia

El jitter log-escala de este protocolo es 3 %, menor que el 5 % usado en otros estudios del proyecto; sus magnitudes de robustez no son directamente comparables.
DIRECT y ROBUST_HARD son controles internos OOF sobre la misma cohorte dev32. Son evidencia más débil que un comparador y una cohorte independientes.

Los hashes de protocolo, inputs, predicciones y fuentes constan en `RESULTS.json` y `INPUT_RECEIPT.json`.
