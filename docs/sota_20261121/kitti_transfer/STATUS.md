# KITTI Tracking 2012 · transferencia externa

Estado: **bloqueada por descarga oficial autorizada**.

La fuente primaria confirma 21 vídeos de entrenamiento y ofrece etiquetas de tracking de
9 MB y calibración de 1 MB. La política vigente exige que cada usuario se registre y declare
la finalidad de uso antes de descargar cualquier dato. La licencia indicada por KITTI es
CC BY-NC-SA 3.0 y la página limita el uso al ámbito académico. No se usó un mirror ni se
intentó sortear el login.

No se encontró una copia adjunta con procedencia autorizada en `artifacts/dataset`, el archivo
local D: o E:. Por tanto no se abrió ningún valor KITTI, no se generaron predicciones ni se
observaron métricas. El protocolo quedó congelado y el runner separa deliberadamente:

1. `inventory`: valida nombres/hashes y dimensiones, sin analizar valores de etiquetas;
2. `predict`: convierte sólo columnas 2D y deja el sufijo 3D como texto opaco; sella CSV;
3. `score`: verifica el sello y sólo entonces convierte `location_z` para el proxy futuro.

Para ejecutar legítimamente, el usuario debe descargar desde su sesión KITTI las etiquetas
de training y aportar dimensiones reales por secuencia obtenidas de imágenes oficiales o de
metadata oficial explícita. Los archivos deben colocarse fuera de Git bajo
`artifacts/dataset/kitti_tracking_2012/`.
