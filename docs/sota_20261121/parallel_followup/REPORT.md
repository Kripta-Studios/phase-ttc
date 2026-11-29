# Memoria del detector y concordancia a frecuencias naturales

## Controles de partida

El emisor de dos redes de eventos localizó 181/226 referencias del primer clip y 194/264 del segundo. Si se permite añadir todas las cajas del instante puntuado anterior, la asignación óptima con IoU ≥ 0,5 localiza 201/226 y 215/264. Este cálculo retrospectivo utiliza sólo cajas e identidades de los instantes puntuados. Indica el margen disponible con cajas arrastradas sin corrección, pero amplía el presupuesto por instante y no evalúa TTC ni asociación desplegable. [Recuento por recorrido](EVENT_MEMORY_BOUND.json)

Descompusimos el cambio de Overall MiD en contribuciones aditivas por recorrido usando los pesos oficiales de cada banda. En el proxy histórico de 69.448 consultas, 22/32 recorridos contribuyen a reducir MiD y 2/32 empeoran en MAE. La diferencia de MiD sigue siendo favorable al excluir cualquier recorrido, con extremos de −0,805 y −0,649. Los productores históricos mantienen exposición a desarrollo. [Proxy histórico por recorrido](HEAD_OOF_DEV32.json)

En el refit exterior anterior, con el 50 % de las consultas de dos fotogramas, 21/32 recorridos contribuyen a reducir el MiD y 13/32 empeoran en MAE. Al excluir un recorrido cada vez, la diferencia de MiD queda entre −3,626 y −2,466. La mejora de MiD en ese panel persiste al retirar el recorrido que más la favorece. [Desglose del panel enriquecido](REFIT_ENRICHED.json)
