# Memoria causal del detector · panel 264

Predicciones selladas antes de abrir referencias; desarrollo expuesto, sin selección.

| Brazo | Propuestas | Localizados | TTC válido | MAE (IC95 secuencia) | Pistas falsas persistentes | Falsas/tick |
|---|---:|---:|---:|---:|---:|---:|
| carry_previous | 5120 | 215/264 | 207 | 4.495 [3.4419499692424353, 5.5712284307125755] | 826 | 30.656 |
| dual_16_16 | 5120 | 194/264 | 177 | 4.512 [3.3338796562273045, 5.636309783188554] | 825 | 30.788 |
| event_corrected_previous | 5120 | 213/264 | 203 | 4.357 [3.2336807092104607, 5.503550476628413] | 804 | 30.669 |

## Comparación con dual 16+16

- `carry_previous` localización: común 194, gana 21, pierde 0. TTC válido: común 171, gana 36, pierde 6; MAE común candidato/dual 4.335476102510005/4.536637217272926 s, Δ -0.2011611147629203 s, IC95 [-0.7325108947572432, 0.3288171239505867].
- `event_corrected_previous` localización: común 192, gana 21, pierde 2. TTC válido: común 169, gana 34, pierde 8; MAE común candidato/dual 4.304346927991716/4.416845111415706 s, Δ -0.11249818342398901 s, IC95 [-0.3525257451409498, 0.14629524427068563].

Pista sin correspondencia persistente: ID con al menos dos ticks puntuables consecutivos sin match IoU 0,5 con una anotación TTC; la tabla cuenta los IDs que además nunca logran match. No implica que toda emisión no anotada sea un objeto inexistente, porque el GT puede ser incompleto.
