# Piloto exterior dev32 · S7 frente a concordancia

## Resultado operativo

La ruta de datos es viable y quedó ejercitada con RGB real, sin abrir Test12 ni
reutilizar features, pesos o predicciones aprendidas históricas. El inventario
label-blind cubre exactamente **69.448 consultas / 32 recorridos**: 3.144 T2 y
66.304 T3. La caché raw canónica completa vive fuera de Git en
`E:/PHASE_TTC_DEV32_RGB_V2/manifest.json`.

Se materializaron desde los TAR públicos dos consultas T2 de dos recorridos que
no pertenecían al P histórico de outer-0/inner-1. Fueron cuatro miembros TAR,
330.588 bytes comprimidos y **4,464 s**. El payload ignorado por Git es
`artifacts/dev32_outer/real_outer0_inner2_2/REAL_RGB.npz`, SHA-256
`9a77814d…cae4`.

Sobre esos datos se ejecutó un productor R_A5 nuevo, semilla 7, sin cargar
checkpoint. Un pase DINOv3 ConvNeXt-L revisión `e959efa…25b3` tardó 8,739 s y
un update auténtico R_A5 2,647 s; el estado cambió y el pico CUDA fue 911,8 MB.
El control B32 posterior tardó 7,689 s en teacher y 2,720 s en el update, con
pico CUDA de 1.286.966.784 bytes. Estos relojes incluyen arranque/JIT y no se
extrapolan a la campaña.

## Pliegue reducido cerrado

### Replay final con todos los componentes originales

Después del diagnóstico inicial se añadió y ejecutó
`operational/dev32_outer/exact_reduced_fold.py`. El replay final está en
`artifacts/dev32_outer/complete_components_fold0_real32_v3/RESULTS.json` y
terminó en **40,120 s**. El panel de replay quedó congelado en
`EXACT_REDUCED_PANEL.json`; el propio recibo registra antes del fit los hashes
del runner, protocolo y panel. P/H/V contienen 32 filas T2 y sus conjuntos de
recorridos son disjuntos.

La cadena ejercitada contiene R_A5, R_C2F, PAIR_R 133D, R_CTX 17D,
RGB_GEO_BAND, clean boost y la puerta de concordancia. PAIR_R y R_CTX usan
semilla 7, exposición escalada de cinco updates y PAIR_R conserva el schedule
agrupado por recorrido (`2384f42e…c8eeb`). El teacher histórico exacto para las
filas dev32 seleccionadas quedó estable antes y después del fit con recibo
`63f4b63d…978809`; no se cargaron checkpoints ni caches de productores
aprendidos.

Este replay **no equivale al S7 oficial**: usa una historia causal L1 en R_CTX
frente a hasta L8 y poblaciones/exposiciones reducidas. El control y la
concordancia dieron 419,523 MiD; la puerta activó 0/32 y por ello ambas
predicciones son idénticas. La cifra es únicamente un control negativo de
ejecución y no evidencia de rendimiento o selección.

La conversión histórica del teacher guardó sólo targets dev32 y no leyó TTC de
reserva ni Test12, pero abrió previamente 14 shards TRAIN40 mixtos con filas
co-residentes. Por eso no se presenta como prueba de ceguera física de sealed8;
sealed8 no se usó en el ajuste ni en las salidas de este replay.

Se cerró un P/H/V de 32 filas T2 por rol, seleccionadas antes del fit:

- P: 19 recorridos, 32 filas; entrenamiento de productores.
- H: 7 recorridos de fold 2, 32 filas; cabeza y boost.
- V: 6 recorridos de fold 0, 32 filas; emisión y score una sola vez.
- Reserva: cero filas abiertas.

R_A5 y R_C2F se inicializaron de cero y ejecutaron las 18 épocas fijadas, una
actualización B32 por época. R_A5 consumió 24,511 s y R_C2F 32,126 s. La cabeza
usó la arquitectura real `ResidualPhaseHead(20)` y la exposición escalada real
(5 updates); el boost usó el `HistGradientBoostingRegressor` congelado y la
puerta exacta de concordancia.

El pliegue es **solo diagnóstico**. Su `RGB10` es un sustituto reducido formado
con salidas de R_A5/R_C2F: no existen todavía PAIR_R/R_CTX outer-fitted y por
tanto no es S7 exacto. Además, el teacher del piloto recortó RGB preparado a
128 y lo interpoló a 256, mientras el teacher histórico autoritativo recortó la
imagen cruda directamente a 256. Modelo, objetivo y update son auténticos, pero
el target teacher de este piloto no se considera equivalente hasta completar la
paridad. La campaña real debe usar `Dev32TeacherView` sellado por token+ROI.

Este párrafo describe únicamente el primer diagnóstico
`reduced_fold0_real32`; el replay final posterior sí incorpora PAIR_R y R_CTX,
con las limitaciones L1/población reducida indicadas arriba.

El score reducido fue 415,0032 MiD tanto para control como para concordancia;
la puerta activó 0/32 filas. Es un resultado negativo esperado en un fit de 32
filas y 5 updates de cabeza. No estima el efecto dev32 completo, no cambia el
resultado head-OOF de −0,750 MiD y no autoriza selección.

Predicciones ignoradas por Git:
`artifacts/dev32_outer/reduced_fold0_real32/PREDICTIONS.npz`, SHA-256
`c107898f…94f5`. Tiempo total del proceso: **205,692 s**.

## Diseño primario propuesto

Una semilla, cinco outer folds y roles disjuntos por recorrido:

| Outer V | filas V | H prefijado | filas H | filas P |
|---:|---:|---:|---:|---:|
| 0 | 11.649 | 1 | 10.277 | 47.522 |
| 1 | 10.277 | 2 | 15.722 | 43.449 |
| 2 | 15.722 | 3 | 16.050 | 37.676 |
| 3 | 16.050 | 4 | 15.750 | 37.648 |
| 4 | 15.750 | 0 | 11.649 | 42.049 |

En cada outer, R_A5 y R_C2F aprenden solo en P; PAIR_R, R_CTX y
`ResidualPhaseHead(20)` aprenden solo en H; el boost geométrico aprende en P+H;
V se abre una vez para las predicciones emparejadas S7/control y concordancia.
El teacher DINO es externo, de cero updates, y puede reutilizar targets
row-locales únicamente tras la verificación token+ROI; no es un productor
aprendido.

Este diseño requiere **10 fits de productor**, no los 225 ajustes del WP1 más
amplio. Suma 234.504 updates de productor. La época WP1 completa en RTX 4090
midió 1.685 updates / 499,98 s; bajo esa evidencia, los productores requieren
unas **19,3 h** de cómputo 4090, antes de inferencia/readouts y contingencia. El
piloto local repetido en memoria dio 1,36 s/update para R_A5 y 1,78 s/update para
R_C2F; aplicado solo como capacidad de cómputo, no como throughput end-to-end,
implica cerca de **102 h** locales. El Mac/MPS no tiene benchmark equivalente y
no se contabiliza aún como acelerador.

La reconstrucción anidada de máxima fidelidad entrenaría cuatro productores
inner más un refit por outer: 50 fits de productor, aproximadamente cinco veces
el presupuesto anterior. No se lanza automáticamente. El diseño P/H/V reducido
es leakage-closed para V, pero usa menos datos y no reproduce el cross-fitting
completo del S7 histórico.

El tiempo de 40,120 s del replay B32 permitiría repetir cinco paneles reducidos,
pero no demuestra que cinco pliegues **completos** quepan en 45 minutos. La
medición de población completa sigue siendo ~19,3 h sólo para los diez fits de
productor, antes de readouts e inferencia. Por tanto no se lanzó la campaña de
cinco pliegues ni se incurrió coste externo; la decisión se tomó por duración
medida, no por el score del piloto.

Se implementó después `operational/dev32_outer/dev32_history.py` usando
directamente `history_observations` y `clock_features`, las APIs históricas de
identidades y relojes. El smoke CPU materializó un panel estratificado de 768
consultas: 256 por P/H/V, en cada rol 128 T2/L1 y 128 T3/L5, cubriendo los 32
recorridos. La paridad contra una reconstrucción independiente por relojes
enteros fue exacta (máximo absoluto 0,0); tardó **5,166 s** y el payload
`artifacts/dev32_outer/stratified_history_panel_768/HISTORY_PANEL.npz` tiene
SHA-256 `4e9da578…ef85b`. No leyó targets ni filas sealed/Test12.

El kit de historial ya no bloquea un panel mayor. Falta medir una pasada estable
de productores y PHASE17 sobre esas 768 filas antes de autorizar cinco folds.
Una extrapolación puramente lineal del replay B32 (8× filas) da ~5,35 min por
fold y ~26,7 min para cinco, más ~26 s de historias; cabe nominalmente en 45 min
locales, pero no se considera presupuesto certificado hasta medir memoria y
throughput B256/microbatch. No hace falta cloud para el siguiente gate.

Las cinco asignaciones mixtas quedaron congeladas antes de abrir nuevos outputs
en `FIVEFOLD_MIXED_PANEL.json` (SHA-256 `413f103a…ece15`). Cada fold contiene
256 P, 256 H y 256 V, con 128 T2 y 128 T3 por rol; H es el bloque cíclico
siguiente y los recorridos P/H/V son disjuntos. Este freeze permite continuar
sin adaptar la selección a resultados intermedios.

## Cinco folds mixtos corregidos

Se ejecutaron cinco folds locales en `artifacts/dev32_outer/mixed_clean_fold{0..4}_256`.
Cada fold usó P/H/V=256, microbatch 32, 128 T2/L1 y 128 T3/L5 por rol. Los
lectores aplicaron pushdown por los 768 tokens congelados; P se abrió para
productores/PAIR, H para normalizador/R_CTX/readout y las predicciones V se
persistieron, hashearon y releyeron antes de abrir sus labels. El boost se
ajustó con P+H según el diseño primario. Los pesos fueron efímeros: se guardaron
predicciones y recibos, no checkpoints. El refit se describe por runner,
recetas, semilla 7 y hashes en `MIXED_CLEAN_EXECUTION_LINEAGE.json`; no se
afirma determinismo bit a bit.

La agregación verificó cinco IDs de fold, V disjuntos, 1.280 tokens únicos y 32
recorridos. Control: **295,507 MiD**, MAE 12,157 s. Concordancia: **292,317
MiD**, MAE 12,134 s. Diferencia concordancia−control: **−3,190 MiD**, IC95%
bootstrap por recorrido [−5,453, −1,193]; diferencia MAE −0,0225 s, IC95%
[−0,0521, 0,0082]. Hubo 410/1.280 activaciones y cero fallos/invalid MiD.

Es un panel enriquecido al 50% T2 frente al 4,53% natural de dev32, con
exposición reducida y contextos L1/L5. No se extrapola a Test12 ni a las 69.448
consultas dev32. La fuente agregada es
`artifacts/dev32_outer/mixed_clean_fivefold_summary/OOF_PREDICTIONS.npz`,
SHA-256 `daaecb48…bd9630`.

## Comandos y artefactos

Los entrypoints son:

```powershell
python -m operational.dev32_outer.inventory ...
python -m operational.dev32_outer.materialize ...
python -m operational.dev32_outer.pilot ...
python -m operational.dev32_outer.reduced_fold ...
python -m operational.dev32_outer.exact_reduced_fold ...
python -m operational.dev32_outer.dev32_history ...
```

`inventory.py` no abre labels ni medios. `materialize.py` crea el shard real
acotado. `pilot.py` mide teacher+R_A5 B2/B32. `reduced_fold.py` cierra el piloto
P/H/V y documenta explícitamente la falta de PAIR_R/R_CTX exactos. Los comandos
completos usados se conservan en el historial del runner y sus argumentos están
expuestos por `--help`.

No se reservó Runpod, no se accedió a Test12 y no se usó ninguna métrica para
alterar ratios, pesos, folds o arquitectura.

