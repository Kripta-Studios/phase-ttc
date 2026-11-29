# Entradas RGB causales para los 32 recorridos de desarrollo

Se verificaron 69.448 consultas distintas en 32 recorridos y la existencia de sus 107 archivos tar RGB. En cada consulta la última disponibilidad de imagen es anterior o igual al corte causal. Se recuperaron 69.032 consultas de cachés históricas de imágenes y se verificó por SHA-256 cada shard reutilizado. Los shards con cualquier token fuera del panel se excluyeron íntegramente. Para completar las 416 consultas restantes se decodificaron las imágenes públicas originales y se reconstruyeron sólo los recortes autorizados. El trabajo local tardó 266,2 segundos y escribió 70.528.161 bytes de shards nuevos. Se compararon los doce campos de un ejemplo por cada combinación de rol histórico y longitud temporal (seis comprobaciones) contra una decodificación nueva. [Recibo y hashes](RECEIPT.json)

El manifiesto de acceso local está en `E:/PHASE_TTC_DEV32_RGB_V2/manifest.json`. Los orígenes de las rutas relativas son la raíz del puerto RGB para `original_port`, la raíz histórica `rgb_cache` para `original_refit` y el directorio del manifiesto para `new`. Los únicos archivos compartidos entre pliegues contienen observaciones públicas derivadas, sin parámetros aprendidos, predicciones ni etiquetas TTC. La lista de tokens que puede leer cada productor la fija su partición. La forma temporal original (dos o tres fotogramas distintos) se conserva.

Desde la raíz del repositorio, para regenerar en otro destino local:

```powershell
.venv/Scripts/python -m operational.dev32_rgb_cache.build --port E:/E_JEPA_TTC_RGB_PORT --refit E:/E_JEPA_TTC_FINAL_REFIT_20261017/rgb_cache --eap E:/eAP_dataset --dest E:/PHASE_TTC_DEV32_RGB_V2 --workers 4
```

La caché resuelve el acceso a imágenes de entrada. La prueba de generalización exterior requiere que el aprendizaje de productores, refinadores y cabezas también excluya los recorridos evaluados.
