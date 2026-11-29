# Prerregistro · diversidad del detector nativo de eventos

Estado al sellar: método fijado antes de producir o puntuar predicciones nuevas del
panel dev20. El panel es desarrollo expuesto y no se usa para selección.

## Hipótesis y única variante

El detector congelado puede perder cobertura por poca diversidad geométrica en las
doce secuencias piloto. Se mantiene exactamente su `CenterDetector`, raster causal de
40 ms, optimizador AdamW, semilla `20261129`, 30 épocas, batch 32, LR 0,001 con cosine,
última época y máximo 32 propuestas. La única variante añade, durante entrenamiento:

- flip horizontal con probabilidad 0,5, como el control;
- escala isotrópica `U[0.85, 1.15]`;
- traslación uniforme e independiente de hasta 8 píxeles del raster (32 píxeles
  nativos) por eje;
- la misma focal y Smooth-L1 del control más `2.0 * (1 - IoU)` entre caja predicha y
  caja objetivo en cada centro positivo.

Las imágenes usan interpolación bilineal y padding cero. Las cajas se transforman con
la misma afinidad y se recortan a 1280×720; cajas degeneradas se descartan. No hay
validación, early stopping, búsqueda, selección de época ni nueva semilla. El candidato
se entrena en las mismas doce identidades piloto y se evalúa una vez en las mismas 20
identidades/160 ticks/226 referencias expuestas que el congelado.

## Comparadores fijados

Todos conservan 32 propuestas por tick como máximo y el mismo tracker, cabeza
`GEO_LEARNED`, calibración isotónica piloto12 y umbral IoU 0,5:

1. `monodgp`: control RGB top-32.
2. `frozen_event`: detector de eventos congelado top-32.
3. `aug_event`: candidato top-32.
4. `frozen_hybrid`: MonoDGP top-24 + hasta 8 congeladas no redundantes (IoU < 0,6).
5. `aug_hybrid`: MonoDGP top-24 + hasta 8 nuevas no redundantes.
6. `combined_event_ceiling`: techo diagnóstico, 16 congeladas + hasta 16 nuevas no
   redundantes (IoU < 0,6); no es un modelo seleccionado ni una oferta de producción.
7. `combined_hybrid_ceiling`: techo diagnóstico, MonoDGP top-16 + hasta 8 congeladas
   + hasta 8 nuevas, cada adición con IoU < 0,6 respecto a lo ya aceptado.

Se reportan localizados/226, TTC válidos, error firmado y MAE. Para cada candidato se
reportan soporte común, ganado/perdido y MAE pareado contra el control correspondiente.
Los IC remuestrean secuencias completas. Se preservan todos los fallos. No se accede a
Test12 ni se contrata cómputo remoto.

## Réplica temporal fijada antes de ejecución

Se usa el segundo clip dev20 ya fijado por
`detector/track_followup_dev20_temporal/tokens.json`, temporalmente no solapado con el
primer panel y sin volver a elegir instantes. Antes de extraer sus rasters se fijan dos
brazos, ambos con máximo 32 propuestas y sin MonoDGP:

1. `frozen32_nms`: NMS greedy en orden de score, IoU < 0,6, top-32 del detector
   congelado.
2. `combined16_16_nms`: NMS greedy IoU < 0,6 por separado en cada red; top-16 del
   congelado seguido de top-16 del candidato aumentado. No se usa supresión cruzada ni
   se rellenan cuotas: esto conserva la regla 16+16 sin favorecer una red a posteriori.

La NMS usa exclusivamente cajas y scores predichos. No usa GT, asignación del tracker ni
TTC. Las dos redes reciben exactamente el mismo raster causal de 40 ms. Se mantienen el
tracker, `GEO_LEARNED`, calibración piloto12, warm-up de ocho ticks, IoU de scoring 0,5,
MAE en soporte común e IC por secuencia. No se ajusta nada con este segundo clip.

### Corrección de equivalencia antes de la réplica exacta

La ejecución 16+16 con NMS separada anterior queda preservada como **variante NMS**: no
es una réplica exacta del brazo del primer panel porque allí las candidatas aumentadas se
suprimían también contra las 16 cajas congeladas ya aceptadas. Antes de una nueva corrida
se fija una réplica exacta que llama literalmente
`_proposal_arms([], frozen_rows, candidate_rows)` y conserva sólo:

- `frozen_event`: top-32 congeladas en orden de score, sin NMS adicional;
- `combined_event_ceiling`: top-16 congeladas y hasta 16 candidatas aumentadas con IoU
  < 0,6 frente a todas las cajas ya aceptadas, exactamente como en el primer panel.

No se modifican pesos, rasters, tracker, cabeza, calibración, warm-up, scoring ni IC. La
corrección se declara antes de producir las nuevas predicciones exactas del clip2.
