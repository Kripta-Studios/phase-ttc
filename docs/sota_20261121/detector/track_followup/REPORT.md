# WP7 · Follow-up de tracking causal persistente

Mismas propuestas congeladas y misma población expuesta; no es CV ni streaming.

| IoU | Tracker | Localizadas | TTC GEO | TTC CS | Switches/pares |
|---:|---|---:|---:|---:|---:|
| 0.5 | followup | 73/165 | 72 | 72 | 31/58 |
| 0.5 | original | 73/165 | 29 | 29 | 43/58 |
| 0.3 | followup | 141/165 | 139 | 139 | 50/119 |
| 0.3 | original | 141/165 | 59 | 59 | 84/119 |

## Soporte pareado

- IoU 0.5, GEO_LEARNED: común 28, nuevo 44, perdido 1; MAE común follow-up/original 5.542884094821979/6.429713313398226 s; MAE nuevo 8.56127800954968 s.
- IoU 0.5, GEO_ROBUST_AUG_CS: común 28, nuevo 44, perdido 1; MAE común follow-up/original 5.801298567674412/5.6387473288899495 s; MAE nuevo 7.712544819189588 s.
- IoU 0.3, GEO_LEARNED: común 58, nuevo 81, perdido 1; MAE común follow-up/original 10.103602622817625/9.33419001760708 s; MAE nuevo 7.328016123586939 s.
- IoU 0.3, GEO_ROBUST_AUG_CS: común 58, nuevo 81, perdido 1; MAE común follow-up/original 8.975350666005856/8.614631164523535 s; MAE nuevo 7.802587939950346 s.

## Gates preregistrados

- localization_identical: `True`.
- iou_0_5_ttc_at_least_37: `True`.
- bootstrap_lower_bound_nonnegative: `True`.
- common_support_mae_noninferior_0_5_seconds: `True`.
- primary_success: `True`.

Predicciones, método, constantes, código, calendario, cajas y checkpoints se sellaron antes de cargar referencias. Las ocho secuencias reservadas no se abrieron.
