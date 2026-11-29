# Seguimiento temporal de la calibración TTC

Resultado primario: **no pasa el gate doble preregistrado**. Con los mismos bytes del
calibrador piloto, `GEO_LEARNED` vuelve a superar a la cabeza original, pero su IC 95 %
frente al prior constante cruza cero.

| Cabeza | Original | Isotónica | Prior | Δ iso−original (IC95) | Δ iso−prior (IC95) |
|---|---:|---:|---:|---:|---:|
| GEO_LEARNED, primaria | 6.8042 | 4.1976 | 5.4383 | −2.6065 [−5.8125, −0.2820] | −1.2407 [−2.4559, +0.2740] |
| GEO_ROBUST_AUG_CS | 6.2824 | 3.5693 | 5.4383 | −2.7132 [−5.5120, −0.6347] | −1.8690 [−3.1768, −0.3085] |

La secundaria robusta sí satisface ambos contrastes, pero la primaria GEO_LEARNED se
fijó antes del scoring y no se sustituye. No se diseña ni selecciona otra variante a
partir de este resultado.

## Soporte, signos y estratos TTC

Los tres brazos tienen cobertura idéntica: 143 matches a IoU 0,5 en 160 instantes,
con 17/20 secuencias no vacías. Para GEO_LEARNED, la isotónica mejora/empeora/empata
en 12/5/0 secuencias y 74/69/0 filas. Para la cabeza robusta son 12/5/0 secuencias y
71/72/0 filas.

El panel contiene 86 TTC reales negativos (60,14 %) y 57 positivos (39,86 %). En la
primaria, original/isotónica/prior predicen respectivamente 79/63/0 negativos y
64/80/143 positivos; aciertan el signo en 102/88/57 filas. MAE por signo real:

| Cabeza | Estrato | n | Original | Isotónica | Prior |
|---|---|---:|---:|---:|---:|
| GEO_LEARNED | negativo | 86 | 4.9537 | 4.3954 | 7.4958 |
| GEO_LEARNED | positivo | 57 | 9.5961 | 3.8994 | 2.3340 |
| GEO_ROBUST_AUG_CS | negativo | 86 | 4.0960 | 3.6648 | 7.4958 |
| GEO_ROBUST_AUG_CS | positivo | 57 | 9.5813 | 3.4251 | 2.3340 |

La isotónica no colapsa al prior positivo: conserva predicciones negativas y reduce
mucho su error en el estrato negativo frente al prior. Sin embargo, para GEO_LEARNED
la evidencia agregada aún no demuestra superioridad al prior bajo bootstrap de
secuencias.

## Denominadores por recorrido

Los denominadores son idénticos para ambas cabezas y los tres brazos:

| Secuencia | n | Secuencia | n |
|---|---:|---|---:|
| 2Y46OkK3ff | 6 | 5ilM1PX2vz | 8 |
| 6WCDpro5rE | 19 | 6h5yRW2LGc | 3 |
| 8SdieOgbva | 0 | 9ITOs4twfk | 7 |
| ClXqVoZOFu | 9 | CzyQ8HKP6X | 4 |
| DGqicHUGWb | 5 | EllUE6bwVp | 9 |
| EuFGqTcqIz | 6 | GjMYZjmSQb | 5 |
| JaGC4Q9pgU | 16 | L36QTEoVkB | 8 |
| OYgB6RGWcq | 15 | Po6ePjWYAz | 0 |
| nRcwUlHyAd | 9 | qGsgzl4Q8B | 6 |
| vWp9XNYQ9V | 0 | xkiVthsGwf | 8 |

## Integridad y alcance

El calendario label-blind contiene las mismas 20 identidades, 320 tokens y cero
timestamps compartidos con el primer panel; el gap mínimo es 16 s. Se usó exactamente
`MODELS.json` SHA-256
`9d201f9e23fbf49cafb3bab8aa450b8f3917076022049d3357ec985ab7e0dcde`,
sin refit ni modificación. Las predicciones calibradas se sellaron antes de la primera
lectura de targets. No se crearon cajas.

El replay registró 2.101,719 s totales: media 105,086 s por recorrido, mínimo 46,559 s
y máximo 229,599 s. Este panel es un **seguimiento temporal expuesto por recorrido**:
aporta timestamps nuevos, pero reutiliza identidades TRAIN40 ya observadas y no es una
cohorte independiente, OOF ni externa.
