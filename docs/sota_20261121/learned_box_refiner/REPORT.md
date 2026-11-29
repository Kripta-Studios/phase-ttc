# Learned carry-box coordinate refinement

Authoritative run: `train_v4`; exposed development only. Predictions for both
panels were sealed before this run opened references. Test12, reserved media,
servers, and RGB were not used.

## Pilot fit and calibration

The refiner used 4,426 mirrored fit pairs, 569 validation pairs, and 586
calibration pairs. Calibration selected residual multiplier 1.05. Smooth-L1
changed from identity/refined by 0.004894/0.004278 on fit,
0.005057/0.005027 on validation, and 0.004239/0.003690 on calibration. At IoU
0.5, localization changed 2,205→2,210 of 2,213 fit objects, 565→565 of 569
validation objects, and 585→585 of 586 calibration objects. Both proposal
producers were supervised on all 12 pilot identities, so validation and
calibration are refiner-disjoint but not end-to-end held out.

## Exposed panels

Both arms contain exactly 5,120 coordinates per panel. Carry coordinates come
from the archived trusted live arm; refinement changes coordinates only.

| Panel | Objects | Carry localized | Refined localized | Common | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|
| 226 | 226 | 191 | 194 | 190 | 4 | 1 |
| 264 | 264 | 215 | 219 | 215 | 4 | 0 |

The fresh tracker/TTC replay cold-starts at the first scored tick and never
substitutes historical emitted TTC. Marginal valid-TTC support changed 161→167
on panel 226 and 186→184 on panel 264. On common valid support:

| Panel | Common | Carry MAE | Refined MAE | Delta MAE | Sequence-bootstrap IC95 |
|---|---:|---:|---:|---:|---:|
| 226 | 160 | 4.702 s | 4.566 s | -0.136 s | [-0.582, 0.233] s |
| 264 | 181 | 4.643 s | 4.725 s | +0.082 s | [-0.356, 0.555] s |

The localization result is positive on both exposed panels, but small and
development-only. Neither paired TTC interval excludes zero, and panel 264
loses two marginal valid TTC outputs; therefore this experiment does not
establish a TTC-error improvement.

## Lineage limitations

Source panel NPZ files also contain labels, but prediction accessed only
`images.npy`, `times.npy`, and `ends.npy`; member hashes and access declarations
are sealed and reverified by the scorer. Event times and causal ends match the
token calendars exactly. Boxes and rasters use the native 1280×720 event plane
with scale four and no RGB projection. The trusted archive lacks detector
scores, so the score-free refiner uses a constant-zero reserved feature and
tracker observations carry inert score 0.5 metadata. See `EXCLUSIONS.json` for
non-authoritative attempts.
