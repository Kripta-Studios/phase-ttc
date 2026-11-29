# Diversidad geométrica del detector · panel 226

Resultado del método prerregistrado; dev20 es desarrollo expuesto y no se usó para selección.

| Brazo | Propuestas | Localizados | TTC válido | Error firmado | MAE |
|---|---:|---:|---:|---:|---:|
| aug_event | 5120 | 114/226 | 107 | -0.980 s | 3.512 s |
| aug_hybrid | 5120 | 155/226 | 152 | -0.107 s | 3.714 s |
| combined_event_ceiling | 5110 | 182/226 | 171 | -0.142 s | 4.325 s |
| combined_hybrid_ceiling | 5120 | 183/226 | 171 | -0.158 s | 4.255 s |
| frozen_event | 5096 | 169/226 | 157 | 0.054 s | 4.361 s |
| frozen_hybrid | 5120 | 180/226 | 166 | -0.030 s | 3.917 s |
| monodgp | 5120 | 146/226 | 144 | 0.609 s | 3.404 s |

## Soporte común y controles

- `aug_event_vs_frozen_event`: común 84, ganado 23, perdido 73; MAE pareado 3.4635393797929614/3.6767170589089853 s; Δ -0.21317767911602398 s (IC95 [-1.174958327825805, 0.5642686027280668]).
- `aug_hybrid_vs_frozen_hybrid`: común 139, ganado 13, perdido 27; MAE pareado 3.6879762757333543/3.668397983935103 s; Δ 0.019578291798252132 s (IC95 [-0.5284092388446576, 0.5510078453609306]).
- `combined_event_ceiling_vs_frozen_event`: común 148, ganado 23, perdido 9; MAE pareado 4.285537366053508/4.283620053590294 s; Δ 0.001917312463212998 s (IC95 [-0.3508980108527355, 0.3277245737545377]).
- `combined_hybrid_ceiling_vs_frozen_hybrid`: común 160, ganado 11, perdido 6; MAE pareado 4.317716962387989/3.9181138890219183 s; Δ 0.39960307336607087 s (IC95 [0.11049197611361382, 0.693864993933668]).

Los brazos `combined_*_ceiling` son techos diagnósticos fijados, no candidatos seleccionados ni ofertas de producción. Los IC remuestrean secuencias completas.

## Decisión

No sustituir el detector congelado. La variante pierde cobertura aislada y en el híbrido. El techo confirma complementariedad geométrica, pero el techo híbrido empeora el MAE común y dev20 no puede usarse para seleccionar una mezcla posterior.
