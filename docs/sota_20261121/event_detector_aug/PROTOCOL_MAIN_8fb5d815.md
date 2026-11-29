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
