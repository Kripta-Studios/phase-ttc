# Replay del resultado NATURAL

El agregado puede reproducirse sin la unidad E y sin volver a abrir etiquetas. Requiere
los cinco directorios `artifacts/dev32_outer/natural_concordance_fold{0..4}_256`, que ya
contienen `SCORED_PREDICTIONS.npz`, y un directorio de salida nuevo.

```powershell
python -m operational.dev32_outer.aggregate_natural `
  --lineage docs/sota_20261121/dev32_outer/natural_concordance/EXECUTED_CODE_LINEAGE.json `
  --protocol docs/sota_20261121/dev32_outer/natural_concordance/PROTOCOL.json `
  --panel docs/sota_20261121/dev32_outer/natural_concordance/PANEL/PANEL.json `
  --census docs/sota_20261121/dev32_outer/natural_concordance/CENSUS.json `
  --fold artifacts/dev32_outer/natural_concordance_fold0_256 `
  --fold artifacts/dev32_outer/natural_concordance_fold1_256 `
  --fold artifacts/dev32_outer/natural_concordance_fold2_256 `
  --fold artifacts/dev32_outer/natural_concordance_fold3_256 `
  --fold artifacts/dev32_outer/natural_concordance_fold4_256 `
  --output-dir tmp/natural_concordance_replay_fresh
```

`output-dir` debe ser inexistente. La reproducción verificada generó bytes idénticos para
OOF, bootstrap y summary; véase `AGGREGATE_REPLAY_RECEIPT.json`.

El scorer original sí se invocó con `--lineage` y verificó los cinco blinds antes de abrir
V, según el comando de ejecución y los cinco `RESULTS.json`. Sin embargo, los hashes de
guardas actuales se documentan como identidad de código ejecutado posterior, no como
attestation temporal externa. La exactitud que queda demostrada es: predicciones selladas,
scored archivos con hashes, replay numérico independiente y replay byte a byte del
agregado. No queda demostrada una marca temporal externa e inmutable del PRE original.
