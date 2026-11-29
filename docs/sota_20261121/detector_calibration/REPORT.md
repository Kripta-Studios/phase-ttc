# Calibración prospectiva del TTC del detector

Resultado primario: **pasa el gate preregistrado**. La isotónica creciente de
`GEO_LEARNED`, ajustada sólo con piloto12 y aplicada después a dev20 congelado, reduce
MAE de 6.0647 s a 3.2140 s. El delta pareado es **−2.8507 s**, con IC 95 % por
bootstrap de secuencias **[−5.0571, −1.0046]**. Su extremo superior queda bajo cero.

| Cabeza | Original | Isotónica | Prior mediana | Δ iso−original (IC95) | Δ iso−prior (IC95) |
|---|---:|---:|---:|---:|---:|
| GEO_LEARNED, primaria | 6.0647 | 3.2140 | 3.7405 | −2.8507 [−5.0571, −1.0046] | −0.5265 [−1.5712, +0.4620] |
| GEO_ROBUST_AUG_CS | 5.8149 | 3.0305 | 3.7405 | −2.7843 [−4.9549, −0.8903] | −0.7100 [−1.8804, +0.3558] |

La isotónica supera concluyentemente a la cabeza original en ambas variantes. Frente
al prior trivial, el punto favorece la isotónica, pero ambos intervalos incluyen cero;
no se afirma superioridad al prior. La cabeza primaria estaba fijada como GEO_LEARNED
antes del scoring y no se eligió por estos resultados.

## Soporte y signos

El detector localizó 146/226 objetos en 160 instantes dev20; 145 emparejamientos a
IoU 0,5 tenían TTC válido y forman el soporte idéntico de los tres brazos. Hubo soporte
en 19/20 secuencias.

| Cabeza | Signos por secuencia mejora/empeora/empata | Signos por fila mejora/empeora/empata |
|---|---:|---:|
| GEO_LEARNED | 15/4/0 (n=19) | 80/65/0 (n=145) |
| GEO_ROBUST_AUG_CS | 12/7/0 (n=19) | 74/71/0 (n=145) |

La referencia contiene 95 TTC positivos (65,52 %) y 50 negativos (34,48 %):

| Cabeza | Estrato real | n | MAE original | MAE isotónica | MAE prior |
|---|---|---:|---:|---:|---:|
| GEO_LEARNED | positivo | 95 | 6.2544 | 2.2152 | 1.4516 |
| GEO_LEARNED | negativo | 50 | 5.7043 | 5.1116 | 8.0893 |
| GEO_ROBUST_AUG_CS | positivo | 95 | 5.6006 | 2.2019 | 1.4516 |
| GEO_ROBUST_AUG_CS | negativo | 50 | 6.2220 | 4.6049 | 8.0893 |

El prior es siempre positivo: acierta signo en 95/145 y falla los 50 negativos. La
isotónica no colapsa a ese prior: emite 36 negativos para GEO_LEARNED y 39 para la
cabeza robusta, con 26 y 30 negativos verdaderos correctamente signados,
respectivamente. El original conserva mayor exactitud de signo (117/145 y 120/145)
que la isotónica (111/145 y 116/145), aunque su magnitud produce más MAE.

## Integridad y temporización

El protocolo se selló antes de observar referencias o métricas dev20. Los modelos se
ajustaron con 72 matches piloto por cabeza, repartidos entre 9/12 identidades con
soporte y peso total uno por secuencia. Después se verificó el artefacto FROZEN del
tracker persistente, se aplicaron los mapas sin etiquetas y se sellaron las 20
secuencias antes de la primera carga filtrada de referencias dev20. No se crearon ni
modificaron cajas.

El replay FROZEN registró 735.126 s totales para las 20 secuencias: media 36.756 s,
mínimo 22.699 s y máximo 53.886 s. Los tiempos por identidad están en `RESULTS.json`.
El panel sigue siendo TRAIN40 históricamente expuesto; esta transferencia interna no
es OOF ni validación externa.

Uso y hash de los modelos persistidos: `MODEL_USAGE.md`.
