# Detector nativo de eventos · panel 226

Evaluación a IoU 0,5 con tracker persistente, `GEO_LEARNED` y calibración isotónica piloto12.

| Brazo | Propuestas | Localizados | TTC válido | Error firmado (IC95) | MAE (IC95) |
|---|---:|---:|---:|---:|---:|
| monodgp | 5120 | 146/226 | 144 | 0.609 [-1.096, 2.502] | 3.404 [2.373, 4.531] |
| event_only | 5096 | 169/226 | 157 | 0.054 [-1.888, 2.304] | 4.361 [3.419, 5.357] |
| hybrid | 5120 | 180/226 | 166 | -0.030 [-1.740, 2.003] | 3.917 [3.097, 4.846] |

## Soporte frente a MonoDGP

- event_only: común 117, ganado 40, perdido 27; MAE pareado candidato/MonoDGP 3.842/3.202 s, Δ 0.641 (IC95 [0.082, 1.271]).
- hybrid: común 135, ganado 31, perdido 9; MAE pareado candidato/MonoDGP 3.576/3.411 s, Δ 0.165 (IC95 [-0.284, 0.645]).

## Control online event-only

El emisor cronometrado localizó 169/226, emitió 157 TTC y obtuvo MAE 4.363 s. El caché offline obtuvo 4.361 s. Son productores distintos y no se mezclan sus métricas. La comparación regenerable registró 8/5096 cajas con diferencia >1 px y 11 discordancias de TTC. No existe medición online del híbrido.

El comparador MonoDGP agnóstico a clase emite 144 TTC; el replay histórico class-aware emitió 145. Son productores distintos y no se sustituyen entre sí.

Corrección: el primer pase contó warm-up y mostró 438. Las predicciones selladas no cambiaron; este scorer independiente exige 160 ticks y 226 objetos.
Los IC remuestrean secuencias completas.
