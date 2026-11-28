# WP7 paso 1 · Control clásico de movimiento local coherente

Estado: **protocolo e implementación congelados antes de puntuar**.  
Población: las doce secuencias del piloto, todas pertenecientes al bloque de desarrollo de
WP7. Las ocho secuencias reservadas en `../PARTITION.json` quedan fuera de este paso y no se
abren ni se sondean.

## Pregunta

¿Agrupar actividad que mantiene movimiento local coherente durante varias ventanas causales
recupera más objetos y más TTC válidos que la heurística del piloto, con exactamente el mismo
calendario, seguidor, cabezas congeladas y máximo de 32 regiones por instante?

Este es un control clásico, sin aprendizaje y ejecutado en CPU. No es un detector final.

## Alcance científico

Las doce secuencias y sus puntuaciones ya fueron observadas en el piloto y en su diagnóstico
de pérdidas. Por tanto, este ensayo es **desarrollo histórico expuesto**. Puede decidir si el
control merece acompañar al detector entrenado, pero no confirma generalización, no crea una
cohorte independiente y no autoriza abrir el bloque reservado.

Los parámetros siguientes proceden del plan de `per_object_events/LOSS_ANALYSIS.md` y quedan
fijos antes de ejecutar. No se barrerán usando las etiquetas del piloto.

## Entrada y causalidad

- Mismo calendario sellado de 12 secuencias y 16 instantes por secuencia que el piloto.
- Ventana de eventos previa de 30 ms por instante; ningún evento posterior al reloj de consulta.
- Mapa `log1p(count)` sobre celdas de 8 × 8 píxeles, como en el piloto.
- Cuatro mapas causales como máximo. Los dos primeros instantes no pueden producir una región
  coherente y permanecen en el denominador cuando corresponda.
- Compensación de traslación global de cada par adyacente, limitada a diez celdas.

La implementación pura está en `operational/detector/motion.py`. No conoce IDs reservados,
medios ni etiquetas; recibe exclusivamente una secuencia cronológica de mapas ya calculados.

## Agrupación fijada

Para cada par de mapas adyacentes:

1. compensar la traslación global por correlación dentro del radio fijado;
2. tomar el residuo positivo, suavizado gaussiano con σ = 0,8;
3. activar celdas con valor al menos `max(0,12, cuantíl 0,90)` y actividad actual positiva.

En el último mapa, una celda solo permanece si su actividad tiene apoyo en al menos uno de los
residuos anteriores dentro de radio Chebyshev de dos celdas (`minimum_support=2`, contando la
celda actual). Después se aplican dos cierres morfológicos 3 × 3. Los componentes deben ocupar
entre 5 celdas y el 25 % del mapa. Se ordenan de forma determinista por masa residual, área y
coordenadas, y se conservan como máximo **32 regiones**.

Esta operacionalización mide recurrencia local causal; no pretende ser flujo óptico ni una
segmentación física exacta.

## Predicción antes de etiquetas

La ejecución se divide obligatoriamente en dos procesos:

1. **Predict.** Leer solo eventos y relojes del calendario archivado, formar regiones, ejecutar
   el mismo `CausalMultiObjectTracker` y las mismas cabezas congeladas `GEO_LEARNED` y
   `GEO_ROBUST_AUG_CS`, y escribir `predictions.json`.
2. **Seal.** `write_sealed_predictions` calcula la huella SHA-256 de los bytes de predicción y
   escribe `seal.json` con las huellas de predicciones e implementación, la configuración y
   `labels_opened=false`.
3. **Score.** `read_sealed_predictions` verifica la huella antes de invocar el cargador de
   referencias. Una discrepancia aborta sin abrir cajas, identidades ni TTC.

Las predicciones selladas, si se ejecutan, irán bajo
`artifacts/sota_20261121/detector/motion/`; no se copian ni duplican medios.

## Métricas fijadas

El score reutiliza el emparejamiento uno a uno del piloto, maximiza primero el número de pares
elegibles y después IoU, sin consultar TTC durante la asociación. Se informará, para umbrales
IoU 0,5 y 0,3:

- 165 observaciones de referencia como denominador esperado del calendario archivado;
- propuestas y propuestas por instante, verificando el máximo de 32;
- observaciones localizadas y cobertura espacial;
- cambios de identidad entre instantes consecutivos;
- observaciones con TTC válido para cada cabeza;
- MAE de TTC condicionado a pareja espacial y salida finita;
- tiempo de construcción de mapas, agrupación, seguimiento y cabeza por separado.

La comparación exacta contra el piloto usa los mismos 96 instantes y reporta diferencias por
secuencia en cobertura IoU 0,5/0,3 y cobertura TTC. El baseline archivado es:

| Umbral | Propuestas | Localizadas | TTC válidos |
|---|---:|---:|---:|
| IoU ≥ 0,5 | 1.838 | 16/165 | 3/165 |
| IoU ≥ 0,3 | 1.838 | 39/165 | 12/165 |

No se elegirá una configuración por superar esos números. Un resultado negativo se conserva.
Las regiones sin pareja pueden contener objetos reales sin anotación TTC; la precisión contra
esas anotaciones es una cota inferior.

## Regla de avance

El control se conserva como comparador de WP7 si mejora la cobertura IoU 0,5 frente al piloto
con intervalo pareado por secuencias que excluya cero, sin reducir cobertura TTC. En cualquier
otro caso se registra como negativo y el detector entrenado se compara igualmente con el
piloto original.

Este resultado nunca abre por sí solo las ocho secuencias reservadas. Rigen además los gates de
WP7 paso 0 y el umbral de utilidad que produzca WP6.

## Estado de ejecución al congelar

No se ejecutó el replay real en este corte. WP6 y la medición de latencia mantenían procesos
CPU/RAM activos; arrancar otra lectura completa habría violado el límite operativo de un solo
proceso pesado para este paquete. Se implementaron y probaron el agrupador y el orden
`predicción → sello → apertura de referencias`. Cuando el host quede libre, la ejecución debe
ser un único proceso CPU y reutilizar los medios existentes, sin copiarlos.
