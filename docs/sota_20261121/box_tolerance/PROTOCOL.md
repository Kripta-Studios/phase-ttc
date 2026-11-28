# Protocolo prerregistrado — WP6 focalizado de tolerancia a escala de caja

Estado: **cerrado antes de ejecutar la medición**. Fecha: 2026-11-28.

## Pregunta y alcance

En TRAIN40, ¿la cabeza `GEO_LEARNED` congelada tolera mejor un error de escala constante
durante toda la pista que ruido de escala independiente entre fotogramas? Este paquete es
un diagnóstico focalizado de desarrollo, no la ejecución completa de WP6.

- Población: las 88.744 consultas públicas de TRAIN40, agrupadas en las 40 secuencias.
- Evaluación: cinco bloques exteriores fijos B0–B4; cada fila se predice con una cabeza que
  no se ajustó con ninguna fila de su secuencia.
- Cabeza: `GEO_LEARNED`, arquitectura y receta de `operational.phase_geometry`, semilla 7.
  Se fijan los cinco estados exteriores ya existentes de `BOX_LEARNED_A` en
  `operational/matched_outer/run/fold*/box_head_seed7.state.pt`. Esos estados usan exactamente
  la variante `GEO_LEARNED`, cuatro bloques de entrenamiento y el quinto como exterior.
- No se usa FCWD, Test12 ni ninguna etiqueta privada. No se selecciona checkpoint con el
  pliegue exterior y no se reentrena con cajas perturbadas.
- CPU: máximo 2 hilos (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`,
  `torch.set_num_threads(2)`).

## Perturbaciones fijadas

La perturbación se aplica a todas las cajas causales de cada pista, alrededor del centro de
la caja, y después se limita al sensor 1280×720. Una misma caja identificada por
`(sequence_id, track_id, frame_timestamp_us)` recibe siempre el mismo valor, aunque aparezca
repetida en varias consultas. No se consulta TTC para perturbar.

1. **Escala constante por pista:** factores ×0,5, ×0,7, ×1,0, ×1,5, ×2,0 y ×3,0.
2. **Ruido independiente por fotograma:** coeficiente de variación objetivo σ = 0, 2, 5,
   10 y 20 %. El factor es lognormal con media 1; la semilla es 20261128. El factor es común
   a ancho y alto dentro de un fotograma e independiente entre fotogramas.

El control ×1,0/σ=0 debe reproducir la geometría original. Las dos etiquetas del control
corresponden a una única condición y se deduplican en resultados.

## Métricas y estimación

- Primaria: Overall MiD oficial, con pesos 0,5/0,3/0,1/0,1 por bandas c/s/l/n.
- Secundarias: error absoluto medio en segundos, error relativo absoluto medio
  `|pred-ttc|/|ttc|`, IoU medio y mediano de la última caja causal de cada consulta frente
  a su original, y MiD por banda.
- Incertidumbre: IC percentil 95 % mediante 10.000 remuestreos de las 40 secuencias
  completas, semilla 20261128. Para Overall se vuelven a agregar las bandas dentro de cada
  remuestreo. Los errores secundarios se agrupan por filas de las secuencias remuestreadas.

## Regla de decisión previa

Una condición es **utilizable** si su Overall MiD es ≤93,7, referencia declarada de
Garl-TTC de eventos en TRAIN40. Para cada familia se informa el nivel más severo utilizable.
La hipótesis principal se considera respaldada si, en niveles no nulos comparables, el ruido
por fotograma degrada Overall más que una escala constante que produzca un IoU medio igual o
menor. Esta comparación por IoU es descriptiva; no se interpola una frontera no medida.

Consecuencia para WP7/WP8:

- si el ruido por fotograma cruza 93,7 con IoU medio ≥0,7, priorizar suavizado temporal y
  reentrenamiento con ruido;
- si las escalas constantes siguen utilizables con IoU cercano a 0,5, el detector puede
  priorizar estabilidad temporal sobre ajuste exacto de bordes.

## Controles y criterios de fallo

- determinismo exacto de factores con la misma semilla;
- invariancia frente a añadir fotogramas posteriores a la consulta;
- coherencia de la misma caja repetida en varias consultas;
- caja válida y limitada al sensor;
- control sin perturbación idéntico a la tabla geométrica sellada (tolerancia 1e-12);
- las predicciones de control deben coincidir con los NPZ OOF sellados junto a los estados a
  tolerancia numérica declarada; si no, se informa la desviación y no se interpreta el estudio.

## Adenda prospectiva 2026-11-28 (antes de medir)

La primera inspección localizó inicialmente solo las predicciones OOF del estudio geométrico,
no sus estados, y el runner quedó preparado para reajustarlos. Antes de que terminase el primer
ajuste y antes de calcular cualquier condición se localizó el conjunto posterior sellado de
`matched_outer`: cinco estados × tres semillas. Se abortó ese ajuste sin resultados y se fijan
los cinco estados de semilla 7 citados arriba. No se emplea ningún estado generado por este
paquete. El SHA-256 individual de los cinco pesos se registra en `RESULTS.json`.

## Entregables y exclusiones

Se generan `RESULTS.json`, `CURVES.csv`, `REPORT.md` y artefactos de trabajo bajo
`artifacts/sota_20261121/box_tolerance/`. Quedan fuera: desplazamiento, pérdida de
fotogramas, identidad, latencia, perturbación combinada, `GEO_ROBUST_AUG_CS`,
`RGB_GEO_BAND` y cualquier afirmación sobre generalización independiente.
