# Fuente primaria y frontera de reproducción

La fuente principal es el artículo **TSTTC** de Shi et al. y su repositorio oficial. El
artículo deriva, para un objeto frontal-paralelo no deformable, la relación
`TTC=(t1-t0)/(1-s(t0)/s(t1))` y plantea por ello TTC como estimación del cociente de escala.
También documenta que Pixel MSE supera al cociente de áreas de cajas, pero es sensible a
cambios de iluminación, alineamiento del centro y detecciones imprecisas.

La implementación oficial `tools/eval_baseline.py` fija en validación seis frames, 125
escalas, ventana de desplazamiento 3 y rango `[0.65,1.5]`. `baseline/ttcmodule.py` conserva
las tres mejores escalas, las pondera por score y convierte escala a TTC. El operador CUDA
oficial evalúa MSE después de escala y desplazamiento.

`RGB-PHOTO-MS-DEV32-OOF` conserva el principio de correspondencia, top‑3, escala alrededor
del centro y búsqueda de traslación, pero es deliberadamente una variante CPU barata:
17 escalas, parches 20/22 px, NCC de luminancia/gradiente y una historia causal de hasta
cinco observaciones. Por tanto, no es una reproducción numérica del Pixel MSE oficial y su
resultado no debe atribuirse al método TSTTC sin esta salvedad.

- [Artículo TSTTC](https://arxiv.org/abs/2309.01539)
- [Evaluador Pixel MSE oficial](https://github.com/tusen-ai/TSTTC/blob/main/tools/eval_baseline.py)
- [Módulo de baseline oficial](https://github.com/tusen-ai/TSTTC/blob/main/baseline/ttcmodule.py)
- [Operador oficial de escala/desplazamiento](https://github.com/tusen-ai/TSTTC/blob/main/baseline/cuda_ops.py)

