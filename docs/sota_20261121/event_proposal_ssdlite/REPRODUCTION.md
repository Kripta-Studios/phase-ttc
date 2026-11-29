# Reproducción

Pesos oficiales:

```text
ssdlite320_mobilenet_v3_large_coco-a79551df.pth
SHA-256 a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2
```

El orden obligatorio es: `freeze`, ambos `predict`, luego ambos `score`. El protocolo
se generó con `datetime.now(UTC).isoformat()` y quedó congelado a
`2026-11-29T20:25:34.310477+00:00`.

```powershell
$w = Join-Path $env:USERPROFILE '.cache\torch\hub\checkpoints\ssdlite320_mobilenet_v3_large_coco-a79551df.pth'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
.venv\Scripts\python -m operational.event_proposal_ssdlite.run predict `
  --panel 226 --eap E:\eAP_dataset --weights $w `
  --media E:\eAP_dataset\data\train.parquet `
  --out artifacts\sota_20261121\event_proposal_ssdlite\panel226_blind_explicit_weights
.venv\Scripts\python -m operational.event_proposal_ssdlite.run predict `
  --panel 264 --eap E:\eAP_dataset --weights $w `
  --media E:\eAP_dataset\data\train.parquet `
  --out artifacts\sota_20261121\event_proposal_ssdlite\panel264_blind_explicit_weights
```

Los scorers usan los mismos `--weights`, `--media` y `--out`, añaden `--garl
E:\GarlTTC_dataset` y verifican el sello antes de cargar referencias.

El replay TTC se congeló sólo después del score de localización mediante
`freeze_ttc_replay`. Después se ejecutó `ttc_replay predict` para ambos paneles y se
sellaron `ttc_replay226_blind/` y `ttc_replay264_blind/` antes de ejecutar
`ttc_replay score`. El protocolo deja constancia de que la localización ya era conocida.
