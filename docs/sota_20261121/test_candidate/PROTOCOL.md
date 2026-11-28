# Protocolo prerregistrado · WP2 candidato de test en pliegues de cabeza

Estado: **cerrado antes de calcular el contraste de este candidato** el 28 de
noviembre de 2026. No se usan FCWD, Test12, etiquetas privadas ni resultados del
servidor. No se prepara un ZIP salvo que se cumplan todas las condiciones de este
documento.

## Pregunta y limitación principal

¿La combinación fija `RGB_ROBUST_CS_GATE` mejora de forma suficientemente fiable
a `RGB_GEO_BAND` en TRAIN40 como para merecer preparación posterior como cuarto
candidato de la cuenta?

WP1 no dispone de productores por pliegue exterior consumibles: su preflight está
bloqueado y no produjo predicciones OOF completas. Por tanto esta ejecución usa
los cinco pliegues de cabeza existentes. Los productores RGB/evento congelados
pueden haber visto las secuencias evaluadas; sólo las cabezas excluyen el bloque
de ocho secuencias evaluado. Este resultado no confirma generalización.

## Población, comparador y candidato fijo

- Población: las 88.744 consultas TRAIN40, cinco bloques completos de ocho
  secuencias, alineadas por `sample_token`.
- Comparador: `RGB_GEO_BAND`, predicciones OOF de los 15 trabajos existentes
  (cinco pliegues por semillas 7, 13 y 21).
- Candidato: `RGB_ROBUST_CS_GATE`, las predicciones OOF guardadas por el estudio
  de puerta de fiabilidad. La rama con contenido usa RGB, geometría robusta y la
  escala causal de contenido de eventos. Se admite únicamente cuando la regla
  fija y sin etiquetas marca geometría no fiable y contenido válido; en el resto
  de filas se devuelve exactamente la rama nula de capacidad emparejada.
- Puerta fija: caja actual truncada, geometría robusta saturada, fuente robusta
  ausente o al menos un borde recortado; además `content_valid == true`. No se
  aprende ni ajusta ningún umbral de puerta en este WP.

No se reentrena ninguna cabeza. Se exigirán identidad de tokens y secuencias,
cobertura exacta por fila y semilla, predicciones finitas antes de puntuación y
huellas SHA-256 de todas las fuentes.

## Política de semillas fijada antes de medir WP2

El brazo primario usará la media aritmética en espacio TTC de las semillas 7, 13
y 21 **sólo si** el experimento independiente y prerregistrado de WP3 sobre
promedio de semillas concluye `PASA` según su propia regla. Si WP3 concluye
`NO PASA`, queda incompleto o no entrega artefactos verificables, el brazo
primario será la variante de **semilla 7** tanto para candidato como para
comparador. No se escogerá una política mirando el resultado WP2.

No se prueban medianas, promedios ponderados, subconjuntos de semillas ni otras
puertas. No hay brazos de sensibilidad que puedan reemplazar al primario.

## Métrica, remuestreo y controles cerrados

- MiD oficial por fila y bandas `c`, `s`, `l`, `n` mediante
  `operational.phase_geometry.metrics`.
- Overall = `0,5 MiDc + 0,3 MiDs + 0,1 MiDl + 0,1 MiDn`; dentro de un estrato se
  renormalizan los pesos de las bandas presentes según el contrato existente.
- Diferencia = candidato menos `RGB_GEO_BAND`; menor es mejor.
- IC 95 % percentil pareado, 10.000 remuestreos de secuencias completas con
  `numpy.random.default_rng(20261128)`. Todas las filas de una secuencia extraída
  permanecen juntas y cada réplica vuelve a calcular el Overall por banda.

La decisión usa `ALL`. Se informan además:

1. bandas `c`, `s`, `l`, `n`;
2. `FREE` y `DIFFICULT` según la puerta fija;
3. `TRUNC` y `NOTRUNC`;
4. `SAT_REAL` y `NOSAT` (las 46 filas reales saturadas no deciden solas);
5. `SYN_SAT` y `SYN_NOSAT` usando las predicciones de encuadre virtual ya
   congeladas;
6. cobertura, fallos oficiales y número de secuencias cuyo MiD medio mejora.

## Regla de decisión endurecida para pliegues de cabeza

El candidato **PASA** únicamente si se cumplen simultáneamente:

1. el extremo superior del IC 95 % de la diferencia Overall en `ALL` es menor
   que **−3,0 MiD**;
2. ninguna banda empeora de forma concluyente: no existe banda cuyo extremo
   inferior del IC 95 % sea mayor que cero;
3. cobertura exacta y cero fallos oficiales para la predicción primaria de ambos
   brazos;
4. las verificaciones de alineación, causalidad heredada y huellas pasan;
5. WP3 determina la política de semillas exactamente como se fijó arriba.

En cualquier otro caso el veredicto es **NO PASA** y no se genera ZIP, recibo ni
fila de envío.

## Proyección descriptiva al nivel de test

Sólo si existe contraste válido se aplicarán los métodos ya publicados de
`docs/sota_20261118/level_gap`: traslado aditivo conservador del delta OOF y
escalado por el cociente de niveles entre pliegues y test. El ancla pública es
23,47 para `RGB_GEO_BAND`. La proyección es un rango descriptivo, no participa en
la decisión y no autoriza acceso al test.

## Test privado y empaquetado

Esta ejecución tiene prohibido abrir entradas o etiquetas Test12, calcular
diagnósticos sobre ellas, contactar CodaBench o subir archivos. Aunque la regla
pasase, la ausencia de productores exteriores completos y la restricción expresa
de esta ejecución impiden preparar un ZIP: se dejaría únicamente constancia de
que el umbral de cabeza fue satisfecho y de qué trabajo faltaría antes de un
eventual paquete autorizado por el propietario.

## Entregables y recursos

`RESULTS.json`, `REPORT.md`, `STRATA.csv`, `BANDS.csv`, predicciones OOF y un
manifiesto con huellas. Código sólo en `operational/test_candidate/` y pruebas
asociadas. BLAS/OpenMP se limitan a dos hilos; no se usa GPU. Ninguna operación
escribe en git.
