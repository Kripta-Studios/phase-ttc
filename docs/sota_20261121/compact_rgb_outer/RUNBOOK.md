# Compact causal RGB outer-fold measurement

The frozen lane reads only raw causal RGB, fixed G10 and the already aligned dev32 identity/truth/control archive. It never opens Test12 or S7 producer features.

Run `extract` first. It opens each relevant NPZ shard exactly once and emits a ~213 MiB `uint8` memmap plus small metadata. Then run all five folds on a CUDA host and evaluate only after exact OOF coverage exists.

```powershell
python -m operational.compact_rgb_outer.extract --manifest E:/PHASE_TTC_DEV32_RGB_V2/manifest.json --s7-predictions docs/sota_20261121/agreement_blend/s7/geometry_phase/PREDICTIONS.npz --geometry-inputs artifacts/sota_20261121/scale_consistency/INPUTS.npz --port-root E:/E_JEPA_TTC_RGB_PORT --refit-root E:/E_JEPA_TTC_FINAL_REFIT_20261017/rgb_cache --output-dir operational/compact_rgb_outer/run/inputs
python -m operational.compact_rgb_outer.train --protocol docs/sota_20261121/compact_rgb_outer/PROTOCOL.json --protocol-sha256 e60e51cab699bc0fe792348901ef7b0c5177dad8438a56ef8994db6e23dd7371 --preparation-receipt docs/sota_20261121/compact_rgb_outer/PREPARATION_RECEIPT.json --manifest E:/PHASE_TTC_DEV32_RGB_V2/manifest.json --geometry-inputs artifacts/sota_20261121/scale_consistency/INPUTS.npz --inputs-dir operational/compact_rgb_outer/run/inputs --s7-predictions docs/sota_20261121/agreement_blend/s7/geometry_phase/PREDICTIONS.npz --output-dir operational/compact_rgb_outer/run/models --device cuda
python -m operational.compact_rgb_outer.evaluate --protocol docs/sota_20261121/compact_rgb_outer/PROTOCOL.json --protocol-sha256 e60e51cab699bc0fe792348901ef7b0c5177dad8438a56ef8994db6e23dd7371 --s7-predictions docs/sota_20261121/agreement_blend/s7/geometry_phase/PREDICTIONS.npz --oof-phase operational/compact_rgb_outer/run/models/OOF_PHASE.npz --training-receipt operational/compact_rgb_outer/run/models/TRAINING.json --output-dir docs/sota_20261121/compact_rgb_outer
```
