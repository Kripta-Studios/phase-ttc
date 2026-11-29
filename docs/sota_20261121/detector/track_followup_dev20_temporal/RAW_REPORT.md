# Confirmación temporal dev20 · asociaciones crudas

Segundo clip no solapado en los mismos 20 recorridos. Este resultado no modifica el gate del primer panel.

| IoU | Tracker | Localizadas | TTC GEO | TTC CS | Switches/pares |
|---:|---|---:|---:|---:|---:|
| 0.5 | followup | 150/264 | 143 | 143 | 42/120 |
| 0.5 | original | 150/264 | 51 | 51 | 91/120 |
| 0.3 | followup | 244/264 | 237 | 237 | 75/208 |
| 0.3 | original | 244/264 | 94 | 94 | 142/208 |

## IoU 0,5 · intervalos por secuencia

- GEO_LEARNED: común 51, nuevo 92, perdido 0; Δ cobertura 34.848 pp [25.175, 45.638]; ΔMAE común -5.204 s [-11.303, 1.926] (n=51).
- GEO_ROBUST_AUG_CS: común 51, nuevo 92, perdido 0; Δ cobertura 34.848 pp [25.175, 45.638]; ΔMAE común -2.275 s [-5.882, 0.627] (n=51).
