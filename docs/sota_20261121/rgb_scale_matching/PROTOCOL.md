# Protocolo prerregistrado · correspondencia fotométrica RGB multiescala

Estado: **congelado antes de leer targets, ajustar o puntuar**. La variante se llama
`RGB-PHOTO-MS-DEV32-OOF`; no es S7, no carga sus pesos y no usa features neurales.

El panel contiene exactamente las 69.448 consultas de los 32 recorridos de desarrollo.
Cada observación debe haber estado disponible antes de su ancla, y cada ancla antes de la
consulta. Se conservan hasta cinco observaciones en 600 ms. Las ocho secuencias reservadas,
FCWD y Test12 quedan cerradas.

Se priorizan los cachés P/H/V de recortes 128 px. Un NPZ solo se abre si todos sus tokens
pertenecen a dev32; si mezcla cualquier identidad reservada, la consulta se decodifica de su
miembro tar individual. Así no se materializan recortes reservados como efecto lateral.

El brazo `PHOTO_MS` adapta el Pixel MSE de TSTTC a CPU: normaliza luminancia y magnitud
Sobel en parches 20/22 px, prueba 17 escalas de 0,65 a 1,45 con búsqueda local 3×3 y
promedia las tres mejores. `BOX_MS` usa la raíz del cociente de áreas de las mismas cajas, observaciones y
tiempos. Ambos tienen idénticos slots, máscara de validez, folds y readout. Los ROI que
excedan la imagen se recortan y se registra la fracción retenida; un caso degenerado se
codifica como inválido en vez de eliminar la fila.

La cabeza fija es `HistGradientBoostingRegressor` (160 iteraciones, 15 hojas, tasa 0,05,
L2 1, mínimo 64 filas por hoja, seed 20261129). Cada predicción es OOF por recorrido usando
los cinco folds preexistentes. No hay búsqueda de hiperparámetros ni selección por score.

Se reportarán Overall MiD oficial, sus bandas, MAE, mediana absoluta, FR y un bootstrap
pareado de recorridos (10.000 réplicas). Es evidencia exploratoria dev32 ya expuesta; no
autoriza abrir la reserva ni afirmar SOTA.

Fuentes primarias: [artículo TSTTC](https://arxiv.org/abs/2309.01539) y
[implementación oficial Pixel MSE](https://github.com/tusen-ai/TSTTC/blob/main/baseline/ttcmodule.py).

