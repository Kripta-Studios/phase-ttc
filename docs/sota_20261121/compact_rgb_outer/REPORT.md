# Compact causal RGB outer-fold result

The fixed five-fold dev32 experiment completed on all 69,448 rows with zero failures and no invalid MiD values. It is a development proxy, not Test12 evidence.

Neither arm passed the preregistered gate against exact S7. The geometry-only agreement candidate changed Overall MiD by **+0.679** (95% CI **[+0.332, +1.029]**) and MAE by **+0.0105 s** (95% CI **[+0.0028, +0.0177]**). The compact RGB+G10 candidate changed Overall MiD by **+0.621** (95% CI **[+0.195, +1.041]**) and MAE by **+0.0175 s** (95% CI **[+0.0083, +0.0262]**). Lower is better. Conditional on this fixed architecture, training schedule, seed and dev32 fold assignment, both candidates were statistically worse than S7 under the frozen agreement tree; this is not a general claim about compact RGB producers.

Against geometry-only, RGB+G10 changed point Overall MiD by **-0.0578** (95% CI **[-0.453, +0.319]**) and pooled MAE by **+0.00702 s** (95% CI **[+0.00164, +0.01195]**). Thus the point MiD was directionally better but inconclusive, while MAE was worse for this adjustment and seed. Per protocol, this negative result must not produce a benchmark package or upload.

[`PER_SEQUENCE.csv`](PER_SEQUENCE.csv) records the same S7, geometry and RGB+G10 metrics for each of the 32 traversals, including point RGB-minus-geometry deltas. It is a deterministic derivative of the sealed OOF predictions and does not alter the scorer.
