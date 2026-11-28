# Entrada RGB P: búsqueda DINO exacta y acotada

Microbenchmark CPU pareado sobre el rol P; no usa GPU, H/V ni targets exteriores. 
Protocolo SHA-256 `7b5e1c42147ebe11bbd4b9cce39dacee997bcc68540865faec5cf849e7a4fba6`.

| ruta | legacy (s) | candidata (s) | aceleración |
|---|---:|---:|---:|
| solo DINO | 0.940 | 0.092 | 10.19× |
| batch P completo | 1.747 | 0.533 | 3.28× |

Las dos rondas favorecieron a la candidata y el gate 1,20× **pasa**. Tensores, dtypes, shapes, hashes de batch y orden de tokens fueron bit-idénticos.

La mejora elimina búsqueda lineal y recargas DINO con un LRU de 64 MiB. Los NPZ están comprimidos, por lo que `mmap_mode` no evita descompresión. No se cambió el collate: el beneficio restante no justifica alterar más superficie sellada en este paso.

Tras el overlay, DINO aislado ocupa 0.092 s frente a 0.533 s del batch completo. El residual descriptivo es 82.7%: la lectura/copia RGB preparada, el collate y la construcción del batch pasan a dominar conjuntamente. Los relojes separados no permiten repartir causalmente ese residual entre esas etapas.

Es un microbenchmark de 256 filas en host compartido. No promete la misma mejora por época: tras optimizar DINO, la lectura/copia RGB preparada y el entrenamiento pueden dominar. El overlay no estaba activo en la época WP1 ya iniciada.
