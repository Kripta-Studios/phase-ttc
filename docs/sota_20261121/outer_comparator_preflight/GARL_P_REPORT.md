# Admisión GARL `visual_only` sobre P

**Estado actual:** `COMPLETE_ONE_P_ONLY_EPOCH`. La época real terminó y su
receipt/checkpoint fueron descargados y rehasheados.

**Veredicto inicial histórico:** `READY_RAW_OFFICIAL_MATERIALIZATION_GPU_BLOCKED`.
Ese gate describe la admisión previa a disponer de la RTX 4090; ya no es el estado
operativo actual.

La población sí coincide muestra a muestra: 53890 tokens únicos de 24 secuencias P. La última pareja temporal cumple la tolerancia oficial de 100 ms en 53890 filas.

El RGB P preparado no es entrada GARL oficial: 53890 filas usan un ROI distinto. Además cambia el orden de normalización, padding y remuestreo. Las dos filas reales inspeccionadas tuvieron igualdad tensorial=False.

`visual_only` está fijado a `visual_lhr.yaml`. Su primera época supervisa dos alturas proyectadas desde geometría 3D; el caché R_A5 solo contiene alturas 2D de bbox y no se sustituyen. La fuente oficial local sí cubre exactamente los 53.890 tokens P con `frame_ttc`, `box3d_h` y `box3d_Fcam`.

El hash canónico del config es el blob Git LF
`ff09557e8526c94b1a654d03e4291adb0dfa8e0e1877ff6709a56e6b45af12b4`.
El checkout Windows observado usa CRLF y tiene SHA
`fe281849d742425d5f8d0705e75b68ac78cbf169918ff8d1ca05a002bb789938`;
al normalizar solo los saltos de línea produce exactamente el blob canónico y el
YAML es idéntico. El runner registra ambos y rechaza cualquier otra diferencia.

## Coste mínimo pendiente

- Filas por época: 53890; batches/updates oficiales: 422 a batch 128.
- RGB uint8 pareado mínimo: 5297602560 bytes; float16 oficial: 10595205120 bytes.
- Shard rotatorio float16 de 256 filas: 50331648 bytes de payload RGB.
- Scratch persistente mínimo teórico con streaming on-demand: 0 bytes de caché RGB; no es compatible todavía con el runner congelado y no se midió rendimiento GPU.

## Gate inicial histórico

Se admitió la ruta cruda oficial y se rechazó el caché RGB R_A5 como entrada. En
ese momento el fit quedó bloqueado hasta disponer de GPU. No se cambió a
`visual_baseline`.

## Materialización reanudable y transferencia

La materialización usa un worker, BLAS=1 y prioridad `BelowNormal`. Una LRU por
worker de cuatro frames completos normalizados reutiliza el frame antes del crop
oficial; el probe real fue bit-exacto y midió 1,62–1,77x de aceleración. No cambia
tokens, targets, orden de muestreo ni tensors guardados.

Los NPZ canónicos permanecen en `E:\PHASE_TTC_GARL_P_VISUAL_CACHE`. La
transferencia usa un spool rotatorio de un solo shard en C: con protocolo
NPZ-atómico, verificación SHA y recibo JSON publicado último. Los índices 0–8 se
transfirieron antes del spool y 9–12 desde el spool histórico. La producción final
se particionó por índices globales, sin cambiar el orden de filas: Windows produce
0–47, el Pod CPU grande 48–178 y el Pod de validación 179–210. El último shard
contiene 130 filas. Cada productor emite recibos y un manifest parcial;
`manifest.json` `COMPLETE` se crea únicamente después de descargar, reconciliar y
verificar los 211 shards.

Las mediciones de los shards 20–21 se excluyen de cualquier cifra de throughput:
incluyeron la transición entre launchers, coordinación del spool y una pausa de
I/O. No son tiempo de entrenamiento ni un benchmark del loader estable.

## Resultado medido de la época real

La época `visual_only` P-only se ejecutó una sola vez en una RTX 4090 bajo el port
moderno Python 3.11.11, PyTorch 2.11.0+cu128 y CUDA 12.8. Procesó exactamente
53.890 filas en 422 actualizaciones (batch 128) en **89,197215453 s**, equivalente
a **604,166842 filas/s** y **4,731089 updates/s**. El pico de memoria CUDA fue
4.018.786.816 bytes. La media del objetivo de entrenamiento fue
18,4228763522; no es una métrica de precisión ni un score oficial.

El orden de muestras fue el shuffle determinista por shard del port, no el
shuffle global del loader upstream. La frase `optimizer factory and order` del
receipt se interpreta como orden de operaciones dentro de cada update
(forward/loss/backward/Adam), según
`GARL_P_EPOCH_ERRATA.json`. Por ello este resultado mide coste port-specific y no
reproduce un endpoint ni un score upstream.

Anclajes verificables:

- manifest P COMPLETE: `0b6a275a395edf59f5cb0655154be82730319e64df9009e6d88302168d3cf1e6`;
- runner congelado: `ff7526634d8fa303e593c4b3f0091847370cd7de852d65b79138b8e6e10d392e`;
- receipt: `ef32dc3c3323f095d10324bd8b98130a4086513f1ec21d74965c9ffa0d05a578`;
- checkpoint: `ba7ebb64af7f13c5b1f492f04d87995b9ee170a2f38ae7bb9fb63c03d745a054`;
- sampler order: `f5edfb56243dbe0e530d0d4677e3a4a25f026f6220dcfaa009de4ae0b4981654`;
- estado inicial/final del modelo: `e2ade74f267e9f6993c71339159d4ea86056e724b663e50056a64afec6f2bd33` /
  `78dbd5dc2d1b69f034af2da9dc502b351156ed7ab8a4c16dcafe4661b7cc738a`.

Receipt local:
`artifacts/runpod_pilot_4090/garl_returns_whbprtt3gpun8y/run/garl_p_outer0_inner1_epoch1/GARL_P_EPOCH_RECEIPT.json`.
