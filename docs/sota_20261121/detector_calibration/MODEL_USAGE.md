# Uso del calibrador persistido

Artefacto: `run/MODELS.json`  
SHA-256: `9d201f9e23fbf49cafb3bab8aa450b8f3917076022049d3357ec985ab7e0dcde`

Cada cabeza contiene los umbrales exactos de una isotónica creciente con clipping
fuera de rango. No requiere refit:

```python
import json
import numpy as np

bundle = json.load(open("docs/sota_20261121/detector_calibration/run/MODELS.json"))
model = bundle["models"]["GEO_LEARNED"]
raw_ttc = np.asarray([2.5, -4.0], dtype=np.float64)
calibrated_ttc = np.interp(
    raw_ttc,
    np.asarray(model["x_thresholds"]),
    np.asarray(model["y_thresholds"]),
    left=model["y_thresholds"][0],
    right=model["y_thresholds"][-1],
)
```

`prior_weighted_median_ttc` conserva el control constante ajustado en piloto. El
artefacto declara el protocolo y los hashes de predicciones/sello piloto usados.
