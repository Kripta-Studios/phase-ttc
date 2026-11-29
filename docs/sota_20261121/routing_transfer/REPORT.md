# FCWD transfer result

The frozen quality router improved the phase-averaged clean/control ensemble in all four
pre-emitted causal box contracts on the three exposed FCWD sessions. This is a descriptive,
RGB-blind supplied-box transfer, not an official benchmark or safety claim.

| Setting | Control macro RTE | Routed macro RTE | Routed - control | Control MAE (s) | Routed MAE (s) | Mean robust weight |
|---|---:|---:|---:|---:|---:|---:|
| P20 | 33.088 | 30.920 | -2.168 | 2.057 | 1.792 | 0.0210 |
| P10 | 34.698 | 31.055 | -3.643 | 2.148 | 1.720 | 0.0247 |
| L50-P20 | 32.455 | 29.975 | -2.479 | 2.033 | 1.734 | 0.0187 |
| L50-P10 | 39.162 | 36.794 | -2.368 | 2.315 | 2.050 | 0.0303 |

All 597 in-support rows had valid routed predictions. Per-session routed-minus-control RTE was
negative in all 12 setting/session cells. The 95% whole-session bootstrap intervals were
`[-6.473, -0.010]`, `[-10.690, -0.091]`, `[-7.409, -0.008]`, and
`[-6.274, -0.290]` respectively. With only three exposed sessions these intervals are
descriptive and should not be read as population-level evidence.

The fixed robust expert had lower macro RTE than routing in every setting (29.989, 22.393,
28.945, and 25.563). The gate assigned only 1.9--3.0% average robust weight, so this external
cohort suggests that the synthetic-jitter quality gate is conservative and does not identify
most of the robust expert's FCWD advantage. The routed result is therefore positive, but the
gap to the fixed robust arm remains the principal transfer limitation.

## Integrity checks

- Five gates were fitted only on clean/jitter dev32 training rows; no FCWD row or TTC entered
  fitting.
- Thirty corresponding expert states were loaded from
  `E:/PHASE_TTC_ROBUST_SCALE_TRAINING`; no expert was refit.
- Gate save/load maximum probability gap: exactly 0.
- Expert-state reproduction maximum OOF TTC gap: exactly 0 s.
- FCWD causal cohort: 630 queries (214/218/198); all anchors exactly matched the previously
  sealed `second_benchmark` cohort.
- Predictions were sealed before targets were opened. Prediction SHA-256:
  `41c56e9ec7ef1895e7a1ab37335b1d98171518b4bbe75d99b5c3dd3f1058a6aa`.
- The scoring stage verifies the prediction, protocol, bundle, and code hashes before opening
  `gt_ttc.csv`.

Machine-readable detail is in `RESULTS.json`, `SUMMARY.csv`, and
`PREDICTIONS_SCORED.csv`. The frozen model bundle and label-free prediction seal are under
`artifacts/sota_20261121/routing_transfer`.
