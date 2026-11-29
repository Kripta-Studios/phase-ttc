# Memoria causal del detector · panel 226

Predicciones selladas antes de abrir referencias; desarrollo expuesto, sin selección.

| Brazo | Propuestas | Localizados | TTC válido | MAE (IC95 secuencia) | Pistas falsas persistentes | Falsas/tick |
|---|---:|---:|---:|---:|---:|---:|
| carry_previous | 5120 | 191/226 | 181 | 4.388 [3.4636007805306734, 5.44979925781834] | 820 | 30.806 |
| dual_16_16 | 5110 | 182/226 | 171 | 4.325 [3.4483343168901377, 5.276687434147148] | 850 | 30.800 |
| event_corrected_previous | 5120 | 192/226 | 180 | 4.598 [3.8246904065938727, 5.429541685042315] | 802 | 30.800 |

## Comparación con dual 16+16

- `carry_previous` localización: común 175, gana 16, pierde 7. TTC válido: común 156, gana 25, pierde 15; MAE común candidato/dual 4.3201732756578775/4.258231302791722 s, Δ 0.06194197286615646 s, IC95 [-0.4421249145326576, 0.5900557480630517].
- `event_corrected_previous` localización: común 175, gana 17, pierde 7. TTC válido: común 155, gana 25, pierde 16; MAE común candidato/dual 4.483574865018344/4.314241329493904 s, Δ 0.16933353552444025 s, IC95 [-0.2993136725210712, 0.5873948110018867].

Pista sin correspondencia persistente: ID con al menos dos ticks puntuables consecutivos sin match IoU 0,5 con una anotación TTC; la tabla cuenta los IDs que además nunca logran match. No implica que toda emisión no anotada sea un objeto inexistente, porque el GT puede ser incompleto.
