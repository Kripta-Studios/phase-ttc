# Optimización exacta de entrada RGB P — protocolo confirmatorio

Fecha: 2026-11-28. Escrito después de una sonda exploratoria acotada y antes de la
medición confirmatoria. La sonda exploratoria no se reportará como resultado.

## Pregunta

¿Puede evitarse la búsqueda lineal y la recarga repetida de shards DINO del rol P
sin cambiar un solo valor, token, orden de batch, target o parámetro científico?

## Alcance congelado

- Solo el rol histórico P de 53.890 filas; no se construyen H ni V y no se leen
  targets exteriores.
- Sidecar `P_DINO_MANIFEST.json` ya verificado y caché RGB preparado ya admitido.
- No se usa CUDA, no se construye modelo y no hay actualización de optimizador.
- El fichero sellado `src/e_jepa_ttc/rgb_port/data.py` no se modifica. La variante
  vive en `operational/outer_comparator_preflight/` y se enlaza a una instancia.
- Un hilo OMP/MKL/OpenBLAS para coexistir con el ajuste WP1.

## Cambio candidato

1. Índice por comienzos de shard y búsqueda binaria, frente al `next(...)` lineal
   sobre 2.774 shards por cada fila.
2. LRU limitada por bytes (64 MiB), frente a cuatro shards. No se usa `mmap`: los
   `.npz` son `savez_compressed` y NumPy no los mapea realmente.
3. Una carga por shard mientras siga dentro del límite; arrays, dtypes, orden y
   comprobación `(ordinal, token)` permanecen iguales.

No se elimina todavía el collate de campos no consumidos. Se medirá como posible
duplicación, pero solo se implementa el cuello DINO si pasa el gate.

## Población y orden

- Primeras 256 filas P con T=3, permutadas con NumPy `default_rng(7)`.
- Ocho batches de 32, el tamaño efectivo congelado de R_A5.
- El SHA-256 del vector de índices y los hashes por batch se guardan.
- Dos rondas contrabalanceadas: `legacy→candidate` y `candidate→legacy`.
- Se mide por separado DINO y el batch P completo en CPU. Inicialización, hashes de
  manifiestos y carga de módulos quedan fuera del reloj.

## Paridad y regla de decisión

- `relation_targets` y `relation_valid`: igualdad bit a bit por batch.
- Batch completo: igualdad de todos los tensores, dtypes, shapes, IDs y orden de
  tokens. Se registra un SHA-256 canónico por batch y ruta.
- La caché candidata nunca puede superar 64 MiB salvo que un único shard sea mayor.
- Se implementa/recomienda solo si ambas rondas son más rápidas y la mediana del
  tiempo total mejora al menos 1,20×. Si el I/O RGB preparado sigue dominando tras
  el cambio, se declara; no se extrapola a tiempo de época ni a GPU.

## Entregables

`P_RGB_IO_OPTIMIZATION_RESULTS.json`, informe generado, helper y pruebas unitarias.
El recibo incluirá hashes del protocolo, código, manifiestos y orden. Ninguna ruta
privada se publica; los paths locales quedan solo en artefactos ignorados.
