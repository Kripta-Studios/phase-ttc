# WP7 · Réplica congelada de asociación en dev20

Veinte secuencias de desarrollo no piloto; 160 instantes puntuados. No es OOF ni se abrió el bloque reservado.

| IoU | Asociación | Localizadas | TTC GEO | MAE GEO (IC95) | TTC CS | MAE CS (IC95) | Switches/pares |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0.5 | followup | 146/226 | 145 | 6.065 [3.907, 8.427] | 145 | 5.815 [3.387, 8.466] | 56/117 |
| 0.5 | original | 146/226 | 34 | 5.881 [1.816, 10.827] | 34 | 5.645 [1.671, 11.225] | 98/117 |
| 0.3 | followup | 198/226 | 197 | 8.221 [5.754, 10.956] | 197 | 7.465 [4.930, 10.304] | 67/164 |
| 0.3 | original | 198/226 | 61 | 8.586 [5.049, 13.147] | 61 | 8.144 [4.171, 13.582] | 124/164 |

## Soporte y deltas pareados

- IoU 0.5, GEO_LEARNED: común 34, nuevo 111, perdido 0; delta cobertura 49.115 pp (IC95 38.679, 59.650); delta MAE común follow-up−original 1.603 s (IC95 0.443, 3.267; n=34).
- IoU 0.5, GEO_ROBUST_AUG_CS: común 34, nuevo 111, perdido 0; delta cobertura 49.115 pp (IC95 38.679, 59.650); delta MAE común follow-up−original 2.540 s (IC95 0.163, 5.818; n=34).
- IoU 0.3, GEO_LEARNED: común 61, nuevo 136, perdido 0; delta cobertura 60.177 pp (IC95 50.678, 69.953); delta MAE común follow-up−original 0.834 s (IC95 -0.808, 2.416; n=61).
- IoU 0.3, GEO_ROBUST_AUG_CS: común 61, nuevo 136, perdido 0; delta cobertura 60.177 pp (IC95 50.678, 69.953); delta MAE común follow-up−original 2.162 s (IC95 -0.069, 5.201; n=61).

## Gates preregistrados

- localization_identical: `True`.
- positive_ttc_coverage_delta_ci_lower_nonnegative: `True`.
- common_support_mae_noninferior_0_5_seconds: `False`.
- primary_replication: `False`.

Denominadores, errores e intervalos proceden de `RESULTS.json`. El bootstrap remuestrea secuencias completas; no trata ventanas como observaciones independientes.
