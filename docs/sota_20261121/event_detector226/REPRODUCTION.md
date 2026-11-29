# Reproducción del detector de eventos y de su latencia

Todos los comandos se ejecutan desde la raíz del repositorio. El calendario de 320 instantes y los productores de las cabezas geométricas se restauran con el [inventario de evidencias](../storage/EVIDENCE_20261129_RECOVERY.md). Los datos originales se obtienen de los distribuidores académicos de eAP y GarlTTC. Las rutas de abajo representan directorios locales elegidos por quien ejecuta el experimento.

## Entrenamiento

```powershell
.venv/Scripts/python -m operational.event_detector226.data --eap E:/eAP_dataset --garl E:/GarlTTC_dataset --cache E:/PHASE_TTC_EVENT226 --workers 4
.venv/Scripts/python operational/event_detector226/train.py --cache E:/PHASE_TTC_EVENT226 --out artifacts/reproduction/event_detector226 --device cuda
```

El proceso conserva las imágenes de 8 bits en GPU y calcula la pérdida en precisión simple con convoluciones en BF16 cuando el dispositivo lo permite. La evaluación emplea las últimas ponderaciones después de 30 épocas. La semilla fija el muestreo y la inicialización. Las implementaciones de convolución pueden cambiar entre dispositivos y versiones. Los pesos, predicciones, hashes y versiones de la ejecución original figuran en el [recibo de entrenamiento](TRAINING_RECEIPT.json).

## Perfilado local

Este comando compila la implementación opcional de histograma para CPU. Requiere GCC con OpenMP. En Linux se compila con `gcc -O3 -fopenmp -fPIC -shared` y se utiliza la extensión `.so`. Cada trabajador utiliza sus propios contadores. El mapa de consulta tiene 1.024 entradas. La cuantización de salida ya ha alcanzado 255 antes de ese límite.

```powershell
gcc -O3 -fopenmp -static -shared operational/event_detector226/raster.c -o E:/PHASE_TTC_EVENT226/raster_omp.dll
.venv/Scripts/python -m operational.event_detector226.latency --cache E:/PHASE_TTC_EVENT226 --eap E:/eAP_dataset --weights artifacts/sota_20261121/event_detector226/model.pt --device cuda --graph --vector-cost --point-only --parallel-raster --raster-library E:/PHASE_TTC_EVENT226/raster_omp.dll --verify-cache --output artifacts/reproduction/event_detector226/latency.json
```

El perfil procesa una ventana causal de eventos por llamada, crea 32 propuestas y asocia los objetos. La cabeza geométrica y su calibrador piloto emiten un TTC para las pistas admisibles. Se mide hasta terminar la serialización. Cada uno de los veinte clips aporta ocho instantes de calentamiento y ocho instantes medidos. La comparación de imágenes contra la caché se ejecuta después de detener el cronómetro. El informe distingue la latencia desde el paquete disponible en memoria y la reproducción que comienza con la lectura HDF5. La captura física y el transporte del sensor quedan fuera de ambas medidas.


## Puntuación del panel con las propuestas selladas

Con la carpeta de evaluación restaurada del archivo local, el siguiente comando vuelve a puntuar únicamente los 160 instantes posteriores al calentamiento. Conserva las predicciones selladas y escribe los resultados en un directorio separado.

```powershell
.venv/Scripts/python -m operational.event_detector226.evaluate score --garl E:/GarlTTC_dataset --out artifacts/sota_20261121/event_detector226/evaluation --report-dir artifacts/reproduction/event_detector226/scoring
```
