# Quality-router transfer to FCWD

This is an external, exposed-cohort transfer of the already successful development-only
quality router. It is descriptive and makes no official FCWD or safety claim.

The only fitted objects are five fold-specific `HistGradientBoostingClassifier` gates. For
fold *k*, the gate is fitted before FCWD inference on the clean and independently scale-jittered
geometry rows of the other four frozen dev32 folds. Labels are only `clean=0` and
`train_jitter=1`; TTC and FCWD data are never used. The classifier recipe is unchanged from
`operational/quality_routing/run.py`: 100 iterations, 15 leaves, learning rate 0.08, minimum
leaf 100, no early stopping, seed 20261129.

The clean/control and robust experts are the corresponding five-fold, three-seed states in
`E:/PHASE_TTC_ROBUST_SCALE_TRAINING` (or an explicitly supplied alternate root). No expert is
refit. For every fold, the three seeds are averaged in benchmark phase. The fold gate mixes
the two expert phases; the five fold outputs are then averaged in phase. The control and fixed
robust comparisons use the same 15-state phase aggregation.

FCWD inputs are the supplied `bounding_box.csv` files and event-stream endpoint scalars for
sessions 1--3. Cropping, coordinate convention, causal availability, 625 ms window, 20/10 Hz
selection and optional 50 ms latency are exactly the implementations in
`operational/second_benchmark/fcwd.py`; path handling also follows
`operational/geometry_robust/fcwd_eval.py`. The method is RGB-blind. All four P20, P10, L50-P20
and L50-P10 settings are emitted without selection.

Execution is split into `fit`, `predict`, and `score`. `fit` persists and hashes the gates,
checks save/load probability parity, and reproduces the upstream held-out expert predictions
from the state files. `predict` verifies every frozen hash, never opens `gt_ttc.csv`, writes the
predictions, and seals them. Only `score`, after verifying the seal, opens targets. Results
report per-session and macro RTE, MAE, phase-MiD context, and paired routed-minus-control
descriptives. With only three exposed sessions, intervals are descriptive.

