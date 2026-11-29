# WP7 · Diseño del seguimiento causal persistente

## Intención

Recuperar historia TTC sobre las mismas 6.144 propuestas RGB congeladas del piloto de doce
secuencias. El seguimiento actual rompe identidades ante empates locales entre muchas consultas
solapadas; este control prueba si una asociación global con movimiento causal mejora la cobertura
TTC sin cambiar localización.

## Alcance y límites

- Población: exactamente las 12 secuencias, 192 imágenes y 96 instantes puntuados ya expuestos.
- No se ejecuta detector, no se cambia top-32 y no se propagan cajas ausentes: cada salida es una
  detección medida del instante actual.
- No se abren las ocho secuencias reservadas. Este resultado no es CV ni prueba streaming.
- Las cabezas TTC, integrales de eventos, calendario y scorer permanecen congelados.

## Alternativas consideradas

1. **Asignación global con centro y escala a velocidad constante (elegida).** Pocas constantes,
   causal, determinista y compatible con la vida corta de 16 instantes.
2. Kalman 8D. Añade covarianzas y ruido difíciles de justificar sin una cohorte label-free de
   ajuste; se descarta para este follow-up.
3. Persistencia por índice/confianza de query. Depende de un orden MonoDGP que no es contractual;
   se descarta.

## Método congelado antes de puntuación

Cada track guarda las dos últimas cajas medidas. El estado usa centro `(cx, cy)` y
`(log(width), log(height))`. La predicción al timestamp actual extrapola por la velocidad de las
dos últimas observaciones, con horizonte limitado a dos pasos de 100 ms. Tracks `tentative`,
`confirmed` y `lost` con hasta dos misses participan en la asignación.

Para cada par de la misma clase se calcula:

```text
center = distancia euclídea de centros / diagonal de la caja predicha
scale  = media(|log(w_det/w_pred)|, |log(h_det/h_pred)|) / log(2)
cost   = 0.50 * (1 - IoU) + 0.35 * min(center, 1) + 0.15 * min(scale, 1)
```

Un par es admisible si `IoU >= 0.05` o `center <= 0.75`, y `cost <= 0.85`. Hungarian minimiza el
coste global; no hay rechazo posterior por margen de ambigüedad. Un track se confirma con dos
hits, permanece perdido dos frames y se cierra al tercero. Un salto temporal mayor de 150 ms
cierra todo. Detecciones no asignadas crean tracks nuevos. Solo asignaciones `confirmed` y cajas
medidas son admisibles para PHASE.

Constantes: `confirm_hits=2`, `lost_ttl_frames=2`, `max_gap_us=150000`,
`prediction_horizon_steps=2`, `minimum_iou=0.05`, `maximum_center_distance=0.75`,
`maximum_cost=0.85`, pesos `(0.50, 0.35, 0.15)`.

## Regla de éxito preregistrada

1. Propuestas, cajas y cobertura de localización deben ser idénticas al tracker original en IoU
   0,5 e IoU 0,3.
2. Primario: cobertura TTC a IoU 0,5 al menos `37/165` (ocho más que `29/165`) y el límite
   inferior del bootstrap pareado por secuencia para el delta de cobertura TTC debe ser `>= 0`.
3. No inferioridad: en el soporte común donde ambos trackers emiten TTC, el MAE de cada cabeza
   no puede empeorar más de 0,5 s.
4. Se reportan por separado soporte común, observaciones recién cubiertas, su MAE, switches y
   pares adyacentes. Menos switches es secundario, no sustituye el criterio primario.

## Integridad

Las predicciones del nuevo tracker se generan y sellan ligando este documento, código,
configuración, inferencia RGB existente, calendario y checkpoints antes de invocar el cargador de
referencias. Cualquier cambio posterior invalida el sello.
