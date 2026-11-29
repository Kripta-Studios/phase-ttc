# Correspondencia fotométrica RGB multiescala · dev32

Estado: **COMPLETE_EXPLORATORY_DEV32**. Variante `RGB-PHOTO-MS-DEV32-OOF`, distinta de S7.

| Brazo | Overall MiD | MAE (s) | MedAE (s) | FR (%) |
|---|---:|---:|---:|---:|
| PHOTO_MS | 147.988652 | 5.653883 | 1.557477 | 0.000 |
| BOX_MS | 59.670391 | 2.100898 | 0.660804 | 0.000 |

## Contraste pareado

Δ MiD PHOTO_MS − BOX_MS: **88.318262** (bootstrap por recorrido 95 % [79.537716, 97.542641]).

Ambos brazos cubren exactamente las mismas 69.448 filas y usan los mismos folds, historial, tiempos y cabeza. Los recortes preparados se abrieron solo cuando su shard era íntegramente dev32; los shards mixtos se evitaron y se recurrió a lectura raw puntual.
Observaciones preparadas: 69032; raw puntuales: 1307; shards mixtos no abiertos: 616.
PHOTO_MS tuvo al menos una correspondencia válida en 69429 consultas; los casos restantes conservaron fila y máscara de invalidez.

## Alcance

exploratory dev32 OOF comparison on an already exposed cohort; not independent confirmation or benchmark SOTA
La fórmula y el barrido se basan en el artículo y baseline Pixel MSE oficiales de TSTTC; esta implementación CPU es una adaptación, no una reproducción numérica del CUDA oficial.
La trazabilidad y las diferencias exactas están documentadas en [SOURCES.md](SOURCES.md).
