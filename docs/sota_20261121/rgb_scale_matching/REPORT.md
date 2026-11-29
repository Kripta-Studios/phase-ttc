# Correspondencia fotométrica RGB multiescala · dev32

Estado: **COMPLETE_EXPLORATORY_DEV32**. Variante `RGB-PHOTO-MS-DEV32-OOF`, distinta de S7.

| Brazo | Overall MiD | MAE (s) | MedAE (s) | FR (%) |
|---|---:|---:|---:|---:|
| PHOTO_MS | 148.020855 | 5.657912 | 1.563409 | 0.000 |
| BOX_MS | 59.646192 | 2.100372 | 0.661869 | 0.000 |

## Contraste pareado

Δ MiD PHOTO_MS − BOX_MS: **88.374663** (bootstrap por recorrido 95 % [79.613703, 97.554906]).

Ambos brazos cubren exactamente las mismas 69.448 filas y usan los mismos folds, historial, tiempos y cabeza. Los recortes preparados se abrieron solo cuando su shard era íntegramente dev32; los shards mixtos se evitaron y se recurrió a lectura raw puntual.
Observaciones preparadas: 69032; raw puntuales: 1307; shards mixtos no abiertos: 616.
PHOTO_MS tuvo al menos una correspondencia válida en 69429 consultas; los casos restantes conservaron fila y máscara de invalidez.

## Corrección de paridad de implementación

Esta evidencia canónica es la reconstrucción corregida: tanto observaciones preparadas como raw usan `measure_cached_batch` (PyTorch) después de la misma proyección de ROI compartida a 128 px. No hubo ajuste, selección ni promoción.
La ejecución original se preserva bajo `original_v1/`; el protocolo previo, el espécimen real de paridad y el recibo comparativo están en `CORRECTION_PROTOCOL.json`, `PARITY_SPECIMEN.json` y `artifacts/rgb_scale_matching_20261129/CORRECTION_RECEIPT.json`.
La rama BOX_MS cambió en 1.932 filas de features (1.901 con cambio directo de slot). No cambió ningún `dt`, edad ni bit de validez. De 2.565 celdas de fase BOX distintas, 2.527 son diferencias <=1e-6 de la proyección float32; las 38 restantes (13 filas) corresponden todas a cajas que cruzan el ROI y por tanto son recortadas en el marco común de 128 px. También cambiaron 1.381 celdas de `roi_retained` por el cálculo de ROI efectivo entero. La auditoría reproducible está en `CONTROL_TRACE_AUDIT.json`.

## Alcance

exploratory dev32 OOF comparison on an already exposed cohort; not independent confirmation or benchmark SOTA
La fórmula y el barrido se basan en el artículo y baseline Pixel MSE oficiales de TSTTC; esta implementación CPU es una adaptación, no una reproducción numérica del CUDA oficial.
La trazabilidad y las diferencias exactas están documentadas en `SOURCES.md`.
