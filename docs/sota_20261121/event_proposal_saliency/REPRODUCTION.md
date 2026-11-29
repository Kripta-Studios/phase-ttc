# Reproducción

Derivación física sin el miembro `boxes`:

```powershell
.venv\Scripts\python -m operational.event_proposal_saliency.cache `
  --source E:\PHASE_TTC_EVENT226\panel `
  --output artifacts\sota_20261121\event_proposal_saliency\label_free_cache226 `
  --tokens artifacts\sota_20261121\detector\track_followup_dev20\tokens.json
```

Reproducción v2 de predicción y sello (posterior al score v1, parámetros invariantes):

```powershell
.venv\Scripts\python -m operational.event_proposal_saliency.run predict --panel 226 `
  --cache artifacts\sota_20261121\event_proposal_saliency\label_free_cache226 `
  --out artifacts\sota_20261121\event_proposal_saliency\panel226_lineage_reproduction
.venv\Scripts\python -m operational.event_proposal_saliency.run predict --panel 264 `
  --cache artifacts\sota_20261121\event_proposal_saliency\label_free_cache264 `
  --out artifacts\sota_20261121\event_proposal_saliency\panel264_lineage_reproduction
```

Puntuación expuesta posterior al sello:

```powershell
.venv\Scripts\python -m operational.event_proposal_saliency.run score --panel 226 `
  --cache artifacts\sota_20261121\event_proposal_saliency\label_free_cache226 `
  --out artifacts\sota_20261121\event_proposal_saliency\panel226_lineage_reproduction `
  --garl E:\GarlTTC_dataset
.venv\Scripts\python -m operational.event_proposal_saliency.run score --panel 264 `
  --cache artifacts\sota_20261121\event_proposal_saliency\label_free_cache264 `
  --out artifacts\sota_20261121\event_proposal_saliency\panel264_lineage_reproduction `
  --garl E:\GarlTTC_dataset
```

`operational.event_proposal_saliency.compare` reproduce el contraste TTC pareado
sólo sobre soporte común y vuelve a verificar el sello del productor.
