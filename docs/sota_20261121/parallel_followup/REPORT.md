# Memoria del detector y concordancia a frecuencias naturales

## Detector en vivo

Los tres brazos emiten hasta 32 propuestas por instante. El arrastre usa cajas del instante anterior en el mismo presupuesto. La corrección estima el desplazamiento y tamaño de esas mismas cajas con los eventos actuales. En ambos clips se puntuaron las salidas del propio emisor cronometrado.

| Brazo | TTC válidos / 226 | p95 en RAM, ms¹ | TTC válidos / 264 | p95 en RAM, ms² |
|---|---:|---:|---:|---:|
| Dual sin memoria | 171 | 11,22 | 179 | 16,51 |
| Arrastre de cajas | **183** | **10,61** | **208** | **15,63** |
| Arrastre con corrección de eventos | 178 | 14,14 | 203 | 17,69 |

¹ Mediana de los p95 de tres pases completos de 160 instantes con orden de ejecución rotado. ² Un pase de 160 instantes en un segundo clip de los mismos veinte recorridos. La frontera cubre desde el paquete residente en RAM hasta el JSON. [Medición y artefactos](../event_detector_memory/TIMING_REPORT.md)

En el primer clip, el aumento de cobertura TTC del arrastre frente al dual fue de **5,31 puntos porcentuales** (IC 95 % por recorrido [0,88, 9,68]). En el segundo fue de **10,98 puntos** [6,44, 15,73]. En las observaciones con TTC en ambos brazos, la diferencia de MAE fue de −0,057 s [−0,555, +0,379] y +0,123 s [−0,249, +0,471], respectivamente. Los intervalos muestran una ganancia de cobertura en estos paneles y dejan abierta la diferencia de precisión. [Cobertura del primer clip](LIVE_COVERAGE_226.json) · [Cobertura del segundo clip](LIVE_COVERAGE_264.json)

Los IDs persistentes que nunca coincidieron con una anotación TTC pasaron de 849 a 814 con arrastre en el primer clip y de 823 a 836 en el segundo. La dirección depende del clip, y una propuesta sin anotación TTC puede corresponder a un objeto real. La corrección con eventos tampoco demostró una ventaja adicional sobre el arrastre. [Soportes y errores del primer clip](../event_detector_memory/TIMING_RESULTS_226.json) · [Segundo clip](../event_detector_memory/TIMING264_RESULTS.json)

## Controles de partida

El emisor de dos redes de eventos localizó 181/226 referencias del primer clip y 194/264 del segundo. Si se permite añadir todas las cajas del instante puntuado anterior, la asignación óptima con IoU ≥ 0,5 localiza 201/226 y 215/264. Este cálculo retrospectivo utiliza sólo cajas e identidades de los instantes puntuados. Indica el margen disponible con cajas arrastradas sin corrección, pero amplía el presupuesto por instante y no evalúa TTC ni asociación desplegable. [Recuento por recorrido](EVENT_MEMORY_BOUND.json)

Descompusimos el cambio de Overall MiD en contribuciones aditivas por recorrido usando los pesos oficiales de cada banda. En el proxy histórico de 69.448 consultas, 22/32 recorridos contribuyen a reducir MiD y 2/32 empeoran en MAE. La diferencia de MiD sigue siendo favorable al excluir cualquier recorrido, con extremos de −0,805 y −0,649. Los productores históricos mantienen exposición a desarrollo. [Proxy histórico por recorrido](HEAD_OOF_DEV32.json)

En el refit exterior anterior, con el 50 % de las consultas de dos fotogramas, 21/32 recorridos contribuyen a reducir el MiD y 13/32 empeoran en MAE. Al excluir un recorrido cada vez, la diferencia de MiD queda entre −3,626 y −2,466. La mejora de MiD en ese panel persiste al retirar el recorrido que más la favorece. [Desglose del panel enriquecido](REFIT_ENRICHED.json)
