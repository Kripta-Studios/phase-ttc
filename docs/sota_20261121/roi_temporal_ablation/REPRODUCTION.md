# Reproducción

Desde la raíz del repositorio, con los datasets reales en las rutas documentadas:

```powershell
$protocol = "docs/sota_20261121/roi_temporal_ablation/PROTOCOL.json"
$hash = (Get-FileHash $protocol -Algorithm SHA256).Hash.ToLower()
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"

.venv/Scripts/python.exe -m operational.roi_temporal_ablation.run prepare `
  --protocol $protocol --protocol-sha256 $hash

.venv/Scripts/python.exe -m operational.roi_temporal_ablation.run score `
  --protocol $protocol --protocol-sha256 $hash
```

Validación de código:

```powershell
.venv/Scripts/python.exe -m pytest tests/unit/test_roi_temporal_ablation.py -q
.venv/Scripts/python.exe -m ruff check operational/roi_temporal_ablation `
  tests/unit/test_roi_temporal_ablation.py
```

El pase observado tardó 1.292,1 s en extraer los HDF5 y 41,7 s en ajustar/puntuar los 15
estados en CPU. La extracción no necesita conservar los HDF5 en RAM.
