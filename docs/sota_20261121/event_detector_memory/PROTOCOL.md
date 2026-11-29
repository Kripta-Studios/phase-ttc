# Prerregistro · memoria causal del detector de eventos

Estado al sellar: comparación fijada antes de producir o puntuar predicciones. Los
dos clips dev20 son desarrollo expuesto; el resultado no selecciona un modelo y no
abre Test12.

## Pregunta y brazos

Se conservan los dos `CenterDetector`, sus pesos, el ráster causal de 40 ms, el
tracker, la cabeza `GEO_LEARNED`, la calibración isotónica piloto12, el calentamiento
de ocho ticks, el umbral IoU 0,5 y un presupuesto máximo de 32 observaciones por tick.

1. `dual_16_16`: emisor congelado; top-16 del detector original seguido de hasta 16
   cajas del detector aumentado con IoU < 0,6 contra lo ya aceptado.
2. `carry_previous`: las cajas de `dual_16_16` del tick anterior se arrastran sin
   cambiar centro ni tamaño. Su score se multiplica por 0,95 y compiten con el dual
   actual por el mismo presupuesto 32.
3. `event_corrected_previous`: usa exactamente las mismas cajas previas y scores del
   brazo de arrastre, pero corrige causalmente centro y tamaño con el ráster actual
   antes de la misma competición.

La competición ordena el pool por score decreciente (actual antes que memoria en
empates). Una candidata se descarta si solapa al menos 0,6 con una caja ya aceptada
de la procedencia opuesta; no se añade NMS dentro de una misma procedencia. Se para
en 32. Así una memoria sólo ocupa presupuesto si vence a una detección actual o si
queda capacidad. La memoria es estrictamente de un tick: ambos brazos reciben el
dual anterior, no su propia salida, evitando una ventaja por acumulación diferente.

## Corrección analítica fijada

No se aprende ni ajusta nada en dev20. Para cada caja previa se suma la actividad de
ambas polaridades del ráster actual de 320×180. En una región de búsqueda que expande
la caja un 25% por lado se calculan cuantiles ponderados 0,10, 0,50 y 0,90 de los
marginales x/y. Si no hay actividad, la caja queda intacta. En otro caso:

- el centro objetivo es la mediana ponderada;
- el ancho/alto objetivo es la distancia q90-q10;
- el desplazamiento se limita a 25% del ancho/alto previo;
- cada escala se recorta a [0,75, 1,25];
- centro y tamaño corregidos son la media 50/50 entre previo y objetivo limitado;
- la caja final se recorta a 1280×720 y conserva el score decaído.

Son constantes analíticas declaradas antes de la ejecución. No se usan referencias,
asignaciones del tracker, TTC ni estadísticas de dev20 para corregir cajas.

## Población, acceso y salidas

Se ejecutan los calendarios congelados `track_followup_dev20/tokens.json` (226
referencias) y `track_followup_dev20_temporal/tokens.json` (264 referencias). La fase
`predict` sólo lee secuencias/ticks presentes en esos calendarios, valida los tiempos
de cada NPZ y sella las predicciones con `references_opened=false`. La fase `score`
verifica el sello antes de abrir Garl mediante el calendario puntuable. No se leen
reservas ni Test12 y no se usa cloud.

Se producen y sellan ambos paneles antes de puntuar cualquiera. Se reporta por panel
y brazo: localización, TTC válido, MAE e IC95 por bootstrap de secuencias. Contra
`dual_16_16` se reportan soporte común, ganancias/pérdidas y MAE pareado con IC95 por
secuencia. Se distinguen (a) IDs emitidos en al menos dos ticks consecutivos sin IoU
0,5, incluso si emparejaron antes o después, y (b) el subconjunto que nunca empareja
con una referencia TTC en todo el clip. Se reportan episodios, longitud máxima,
emisiones, IDs y tasa por tick. "Sin correspondencia" no prueba que el objeto sea
inexistente: las anotaciones TTC pueden ser incompletas.

