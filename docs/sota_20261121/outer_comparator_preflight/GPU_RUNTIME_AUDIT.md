# Auditoría de rendimiento GPU: R_A5 y GARL P

Fecha: 2026-11-28. Alcance: lectura de código y recibos existentes; **cero ejecuciones GPU y cero actualizaciones de optimizador**. Este documento no modifica ni reinterpreta los pilotos cronometrados.

## Decisión

- **Caché R_A5:** mantener el overlay LRU admitido. Es la única optimización con beneficio medido y paridad bit a bit.
- **Prefetch R_A5:** candidato razonable, pero no admitido todavía. El runner exacto no usa memoria pinned ni solapa la preparación CPU con GPU.
- **Prefetch GARL:** candidato razonable, pero no admitido todavía. Ya usa `pin_memory=True` y H2D `non_blocking=True`; `num_workers=0` impide preparar el siguiente batch mientras se ejecuta el actual.
- **CUDA Graphs R_A5:** no viable sobre el camino histórico sin refactor científico y una nueva paridad. Hay sincronizaciones host dentro de forward/loss y firmas físicas variables T2/T3.
- **CUDA Graphs GARL:** técnicamente investigable solo como probe aislado B128 de forward/backward. No está admitido ni medido. El batch B2 final debe seguir eager, y el paso Adam debe quedar fuera de la gráfica salvo que se cambie y revalide el optimizador.

No se añadió un ejecutable CUDA Graph no probado: sin GPU no se puede verificar que la captura restaure correctamente buffers BatchNorm, gradientes y estado de Adam. Integrarlo ahora produciría una apariencia de optimización sin la evidencia de equivalencia solicitada.

## R_A5: ruta real

Runner: `operational/outer_comparator_preflight/r_a5_inner_epoch.py`, invocado por `p_rgb_linux.py run-r-a5`. El contrato congelado es seed 7, batch efectivo 32, AdamW, 53.890 filas P y 1.685 updates por época (1.684 B32 + una cola B2).

La población contiene 2.406 muestras T2 y 51.484 T3. `EffectiveSource.batch` conserva el orden del sampler dentro de cada T, agrupa por T en orden ascendente y produce uno o dos `ObjectEventV4Batch` físicos por update. Por tanto, aunque el batch lógico sea B32, las firmas reales varían entre `[n2,2,C,128,128]` y `[n3,3,C,128,128]`, con `n2+n3=32`, más la cola B2. No hay padding ni duplicación.

### Sincronizaciones y E/S

El hot path exacto presenta:

1. `model._forward_impl` convierte a `bool` dos reducciones CUDA sobre `delta_t_s`;
2. `causal_scale_ttc_loss` obtiene por `.item()` los conteos physical, supervised, extent, geometry, pair y temporal cuando no recibe `PreparedTargetCounts`;
3. `effective_loss` convierte a `bool` la finitud de la relación DINO;
4. `_one_historical_update` copia `total` a CPU cada batch.

El número exacto de sincronizaciones depende de si el batch se divide en T2/T3, pero no es capturable como una sola gráfica mientras estas decisiones Python dependan de tensores CUDA. El runner tampoco usa el `BoundedRGBPrefetch` de `operational/final_refit/producers.py`: construye el batch en el hilo principal y hace `.to(device)` bloqueante sobre tensores CPU no pinned.

La evidencia disponible sí mide la caché: `P_RGB_IO_OPTIMIZATION_RESULTS.json` comparó ocho B32/256 filas, en dos órdenes contrabalanceados, sin GPU. El overlay preservó tokens y hashes de tensores bit a bit y redujo la mediana del full batch de 1,74685 s a 0,53278 s para los ocho batches (**3,2787×**). La lectura DINO bajó de 0,93974 s a 0,09219 s (**10,1935×**). Esto prueba el beneficio CPU acotado, no una aceleración de época GPU.

El intento parcial anterior mostró utilización GPU irregular asociada a E/S de shards, pero su época no fue válida como medida histórica porque la primera versión del runner reducía incorrectamente los microbatches. Solo sirve como indicio de que la alimentación merece medición, no como speedup.

### Por qué no capturar o rellenar ahora

Padding T2/T3 alteraría las llamadas de dropout en modo train y exigiría enmascarar todas las reducciones y conteos; también cambiaría el orden de operaciones que ya tiene recibo de igualdad bit a bit. Capturar una gráfica por cada mezcla `(n2,n3)` evitaría padding, pero multiplica pools privados y no elimina las decisiones `.item()/bool`. Antes de reabrir esa opción hay que mover conteos/validaciones al host, demostrar tres updates mixtos y cola B2 contra eager, y volver a sellar el hash del core de paridad.

## GARL visual_lhr P: ruta real

Runner: `operational/outer_comparator_preflight/garl_p_epoch.py`. Entrada caché `[B,2,3,128,128]` float16; cada fila se convierte en CPU a float32 y el modelo recibe `[B,6,128,128]`. Targets: TTC `[B]` y altura visible `[B,2]`. Seed 7, Adam oficial, B128.

Los shards son 210×256 + 130 filas. El sampler conserva localidad de shard y produce 420 batches B128, luego B128+B2 del shard final: 422 updates totales, sin padding ni repetición. Solo existen dos firmas GPU, y la cola B2 representa un update.

La versión auditada ya mantiene `loss_sum` en GPU y solo hace `.cpu()` al final; los mensajes cada 50 updates contienen contadores CPU. También usa memoria pinned y copias H2D no bloqueantes. Sin embargo, `VisualPCache` mantiene un único NPZ descomprimido activo, `__getitem__` hace `float16.astype(float32)` por fila y el DataLoader usa cero workers. La caché rotatoria float16 ocupa ~50,3 MB por shard; dos batches float32 RGB rondan 100,7 MB antes de targets/overhead. Un worker persistente con `prefetch_factor=2`, o un collate contiguo por slices de shard, podría solapar CPU/H2D, pero no hay medida completa que establezca que esa fase domina.

El modelo oficial usa BatchNorm en modo train. La captura de forward/backward actualiza `running_mean`, `running_var` y `num_batches_tracked` durante la propia captura. Un probe correcto debe restaurar esos buffers antes del replay medido. El Adam oficial se crea sin `capturable=True`; por eso cambiar el step para incluirlo en una gráfica dejaría de ser el camino oficial.

## Microbenchmark CUDA Graph propuesto, no ejecutado

Solo GARL B128 supera el preflight estático para un probe. Debe vivir fuera de `garl_p_epoch.py`, no escribir checkpoints y usar exactamente el primer B128 emitido por `ShardBatchSampler`. Contrato de admisión:

1. dos modelos/Adam con estado inicial idéntico y el mismo batch ya residente;
2. brazo eager: forward_train de epoch 1, suma del mismo diccionario de losses, backward y step Adam oficial;
3. brazo graph: warmup en un modelo descartable; captura de **solo** forward/backward; restauración de todos los parámetros y buffers BatchNorm después de capturar; un replay; step del mismo Adam fuera de la gráfica;
4. comparar claves y valores de loss, todos los gradientes, todos los parámetros, buffers BatchNorm y estado del optimizador; registrar máximo absoluto/relativo y hashes;
5. medir con eventos CUDA, sincronizando solo fuera de la región; separar coste de captura, replay, eager y H2D;
6. repetir en B2 solo para demostrar que el fallback eager conserva la cola y el orden; no rellenar B2 a B128;
7. rechazar el candidato ante cualquier gradiente ausente, diferencia de claves, no finito, cambio de orden o peso fuera de la tolerancia prerregistrada.

Este probe no puede considerarse preparado como evidencia hasta ejecutarse en la misma RTX 4090/versión Torch del piloto. La ganancia potencial depende de que el forward/backward sea launch-bound; ni el código ni los recibos actuales demuestran esa condición.

### Estado del probe opt-in

Se implementó posteriormente `operational/outer_comparator_preflight/garl_cuda_graph_probe.py`, separado del runner sellado. El primer intento en la RTX 4090 del 28 de noviembre falló en preflight antes de construir el modelo o usar GPU: el checkout Linux tenía el YAML oficial con LF (`ff09557e…`) mientras la constante inicial correspondía al mismo contenido con CRLF (`fe281849…`). El recibo remoto registra `scientific_optimizer_steps=0`, ningún checkpoint y error de identidad de configuración; no se relanzó en esa ventana.

La corrección ancla la procedencia al commit `25666124…` y a los blobs Git de configuración (`9462d7e…`) y modelo (`0674310…`), aceptando solo normalización LF/CRLF. El preflight CPU posterior pasó sobre las primeras 128 filas reales del shard sellado `shard-00000`: SHA del shard `21bba711…`, input `[128,2,3,128,128]`, 24.567.554 parámetros, 53 BatchNorm, cero Dropout, Adam `lr=0.001`, `weight_decay=0`, y forward real B2 finito. [Recibo CPU](GARL_GRAPH_CPU_PREFLIGHT_LOCAL.json).

El probe GPU definitivo se ejecutó después de la época GARL en una RTX 4090, Python 3.11.11, Torch 2.11.0+cu128. **Decisión: `NO_ADMITIR_CUDA_GRAPH`.** Output y loss fueron exactamente iguales, pero la comparación de 163 gradientes falló el contrato `atol=1e-6`, `rtol=1e-5`: máximo absoluto `9,536743e-6` en `backbone.conv1.weight`. Aunque los 322 parámetros/buffers posteriores a Adam y los 489 tensores de estado del optimizador quedaron dentro de tolerancia, el criterio prerregistrado exigía que pasaran todas las comparaciones. No se relaja a posteriori.

El beneficio tampoco compensa reabrir el contrato: diez repeticiones residentes B128 midieron 51,516 ms wall eager frente a 50,783 ms graph, speedup descriptivo **1,0144×**; por eventos CUDA, 51,452 frente a 50,457 ms, **1,0197×**. La captura costó 0,233 s. El probe emitió además una advertencia de mismatch de stream en `AccumulateGrad`, coherente con que la captura forward/backward no sea transparente en esta ruta. [Recibo GPU](../../../artifacts/runpod_pilot_4090/returns/garl_cuda_graph_probe/RESULTS.json), SHA-256 `d9953eca1e2aaddde042e8c14544fc1a12baa2d73adb35f1d9003021de5b919f`.

## Siguiente medición de bajo riesgo

Antes de CUDA Graphs, medir fuera del piloto 32 batches consecutivos con eventos CUDA y reloj host, separando: espera del loader/prefetch, pin+H2D, forward, backward y optimizer. Comparar eager actual contra prefetch depth 2, con orden de tokens, losses, gradientes y pesos iguales. Solo si el tiempo GPU domina y la latencia de lanzamiento es apreciable se justifica ejecutar el probe B128 anterior. La medición del piloto oficial debe continuar usando el runner congelado hasta que un recibo de paridad admita expresamente el cambio.
