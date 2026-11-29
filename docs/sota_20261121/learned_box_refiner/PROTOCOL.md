# Preregistration: train-only carry box refinement

Frozen before this run's panel prediction/scoring.  The panel is already exposed
development evidence and earlier carry-gap results motivated this refinement;
this is not a prospectively blind benchmark.  It does not
touch Test12, reserved media, or a server.

## Population and split

Only the twelve box-labelled raster archives physically present in
`E:/PHASE_TTC_EVENT226/train` may be used for fitting, validation, or
calibration.  Identities are ranked by SHA-256 of
`learned_box_refiner_v1:<sequence_id>` and assigned 8/2/2:

- fit: `LMHPShQkaU`, `A1Nhv0KtmL`, `pakWgyPNTL`, `q2k6O0X6JY`,
  `qoohcdtLDH`, `2cyv0Oedzg`, `pzJcg1OCfc`, `OBneIVg4Cw`;
- validation: `t79dBxj1WS`, `2JkLL5W891`;
- calibration: `eX8t2nGd6O`, `Z30i8WuL2N`.

No panel identity or panel label participates in fitting or calibration.  The
two frozen proposal producers were previously trained on all twelve pilot
identities, so the 2/2 refiner validation/calibration roles are not end-to-end
held out from upstream producer supervision.  Their role is diagnostic and
scalar calibration only; all producer checkpoint hashes and training identities
must be emitted in the training receipt.

## Fixed proposal and target contract

At every tick, reproduce the already frozen dual 16+16 detector proposals and
the one-tick carry competition in `operational/event_detector_memory/selection.py`.
Coordinate refinement happens **after** `compete`; it neither changes scores nor
ordering and must return exactly the same proposal count (at most and normally
32).  Pilot targets use one-to-one Hungarian matching by IoU and retain pairs
with initial IoU >= 0.10.  Zero-padded invalid pilot boxes are ignored.

## Frozen regressor and criterion

For each selected box, extract a 4x4 grid over a 25%-expanded crop of the actual
two-polarity causal raster.  The cached raster is already clipped log-count; the
refiner applies a second fixed `log1p(value)/log(256)` compression before
pooling. Per-cell mean and standard deviation (64 values)
plus normalized centre, log width, log height, and one reserved constant-zero
slot (5) form a 69-value, score-free feature vector.  Proposal score is
deliberately excluded because the trusted archive preserves selected/emitted
coordinates and order but not scores. A CPU MLP `69 -> 32 -> 16 -> 4`, with SiLU
activations and `tanh` output, predicts `(dx/w, dy/h, log(w'/w), log(h'/h))`.
Centre shifts are bounded to +/-0.25 box dimensions and log-scale changes to
+/-0.35.  The training criterion is Smooth-L1 on clipped residual targets plus
0.02 times mean squared predicted residual.  AdamW, learning rate 0.001,
weight decay 0.0001, cosine decay, batch 256, 60 epochs, seed 20261129.  The
last epoch is used; validation cannot select a checkpoint or hyperparameter.

Horizontal reflection of both feature crop geometry and target residual is the
only augmentation.  A fixed scalar multiplier is selected on the two
calibration identities from `{0, .025, ..., 1.25}` by minimum mean Smooth-L1 in
residual space, with the smaller multiplier winning ties.  This scalar is then
frozen.

## Exposed-panel evaluation

Run label-free prediction on the exact trusted `carry_previous` selected boxes
and actual cached rasters for both panel calendars.  Seal proposals, model,
protocol, raster caches, and token calendars before opening panel references.
Although source NPZ archives also contain a `boxes` member, prediction may read
only `images`, `times`, and `ends`; the seal records member-level hashes and the
member access allow-list.  Source-archive finiteness is not evidence of
same-frame geometry: the receipt must bind event timestamps/ends, the native
1280x720 event coordinate convention, and the identity raster-to-native scale
of four.  No RGB projection is performed by this refiner.
The trusted archive exposes all 32 selected/emitted box coordinates but not
proposal scores. Coordinates and row order therefore come exactly from the
archive. Scores are excluded from refiner features; reconstructed scores are
carried only as inert `DetectionObservation` metadata and are not consumed by
tracker association. This is coordinate parity, not archived score parity.
Primary localization is one-to-one recall at IoU 0.5, comparing unmodified
carry with refined carry.  Also report common/gained/lost reference support and
proposal-count parity.  If tracker/TTC replay is feasible, rerun the tracker and
geometry head from refined coordinates and report those newly emitted results;
historical emitted TTC values must never be substituted.

CPU and OpenMP threads are capped at four.  GPU is not required by this
low-cost experiment.
