# Latencia y cobertura del mismo productor

La ruta nativa recibe los eventos de los últimos 40 ms, forma el ráster en CPU con cuatro histogramas privados, ejecuta en la RTX 5070 Ti el detector y la decodificación con un grafo CUDA, asocia en CPU con costes vectorizados y emite el TTC geométrico calibrado en JSON. Se midió con lote uno. La ventana de 40 ms representa el pasado disponible en el momento de la consulta. La adquisición y el transporte físicos quedan fuera de la medición.

| Proceso nuevo | Paquete en memoria hasta JSON, p95 (ms) | Desde lectura HDF5, p95 (ms) |
|---|---:|---:|
| 1 | 11,792 | 107,856 |
| 2 | 11,157 | 84,618 |
| 3 | 8,660 | 53,568 |

Cada proceso verificó las 320 imágenes de eventos contra la caché y midió los 160 fotogramas posteriores al calentamiento. Los tres emitieron el mismo SHA-256. Sobre ese JSON exacto, el emparejamiento uno a uno a IoU ≥ 0,5 localizó 169/226 y encontró TTC válido en 157/226. El MAE en esos 157 fue 4,363 s. De 5.096 propuestas, 4.927 quedaron sin pareja entre los objetos de referencia. Las anotaciones cubren un subconjunto del tráfico visible. [Cobertura de la salida cronometrada](ONLINE_COVERAGE.json) · [Primera repetición](REPEAT_1.json) · [Segunda](REPEAT_2.json) · [Tercera](REPEAT_3.json)

La implementación puntual usa los mismos pesos y calcula las operaciones que contribuyen a la salida TTC. Un perfil anterior con el grafo y todas las salidas auxiliares registró p95 de 28,89 ms para el paquete en memoria. La carga del equipo varió y los perfiles se tomaron en momentos distintos; no puede asignarse toda la diferencia a la simplificación de la cabeza. La réplica de tres procesos se fijó después de observar el primer tiempo bajo 20 ms. [Diseño de repetición](LATENCY_REPLICATION.md) · [Perfil anterior](LATENCY_CUDA_GRAPH.json)

El ráster de cuatro trabajadores coincidió píxel a píxel con la referencia NumPy. El ensayo aislado de veinte paquetes alternó el orden de ambas implementaciones y midió p95 de 8,61 ms para el ráster nativo y 164,54 ms para NumPy bajo la carga de aquel momento. El p95 de cada etapa no se puede sumar para reconstruir el p95 del sistema. [Microbenchmark](RASTER_TIMING_PARALLEL.json) · [Reproducción](REPRODUCTION.md)
