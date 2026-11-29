# Frozen detector transport to DSEC-Detection

## Outcome

The frozen eAP-trained event detector transports poorly to the preregistered
`thun_00_a` DSEC-Detection screen.  On 160 fixed timestamps it localizes 43 of
610 class-agnostic boxes at IoU 0.5 (7.05% recall); class-agnostic AP50 is
0.00214.  For the preregistered vehicle-like subset it localizes 40 of 450 boxes
at IoU 0.5 (8.89% recall); AP50 is 0.00276.

These are negative transport results.  They do not support an external
localization claim for the frozen detector.

The previously frozen dual 16+16 candidate and its one-tick carry were then
run retrospectively on the identical calendar.  The dual detector raises
all-class IoU-0.5 recall from 7.05% to 11.64% and the carry reaches 10.98%.
Thus the augmented detector's complementarity partially transports, but the
carry-specific improvement does not: against dual 16+16, carry gains seven
boxes and loses eleven (net -4) on the separately named per-reference
any-proposal IoU-0.5 eligibility diagnostic.

## Frozen protocol

The candidate sequence, scaling, category mapping, calendar rule, metrics and
1 GB download budget were recorded in `PREREGISTRATION.json` before downloading
or reading `tracks.npy`.  The checkpoint remained byte-identical and ran in
evaluation mode on CPU with one PyTorch thread.

The source 640x480 distorted event view was scaled uniformly by 1.5 to 960x720
and padded 160 pixels on each horizontal side.  Both events and boxes received
the same transform.  Each inference used only events in the causal interval
`[t-40 ms, t)`.  The detector emitted its fixed top 32 raw sigmoid peaks; no
score threshold, NMS, fitting or post-hoc selection was introduced.

The official extension README states that labels occupy the distorted event
view and defines timestamps in microseconds and boxes as top-left `x,y,w,h`.
The observed label clock lies inside `event_t + t_offset`; 238 of 239 label
timestamps were eligible after the initial 40 ms, and the frozen integer
linspace rule selected 160.

## Results

| Population | GT boxes | Predictions | Recall @ 0.3 | Recall @ 0.5 | Mean best IoU | AP50 |
|---|---:|---:|---:|---:|---:|---:|
| All classes | 610 | 5,120 | 16.72% | 7.05% | 0.1249 | 0.00214 |
| Vehicle-like | 450 | 5,120 | 21.33% | 8.89% | 0.1517 | 0.00276 |

### Frozen dual and carry follow-up

| Arm | Recall @ 0.3 | Recall @ 0.5 | Mean best IoU | AP50 |
|---|---:|---:|---:|---:|
| Frozen event | 16.72% | 7.05% | 0.1249 | 0.00214 |
| Dual 16+16 | 21.31% | 11.64% | 0.1776 | 0.00582 |
| Carry previous | 19.18% | 10.98% | 0.1766 | 0.00684 |

The follow-up reproduces the frozen-event metrics exactly.  The primary recall
and precision values above use the preregistered score-ordered one-to-one greedy
matcher.  A separate per-reference diagnostic asks whether *any* proposal
reaches IoU 0.5 for each GT box, without one-to-one assignment.  Under that
diagnostic, dual 16+16 versus frozen has 37 common, 34 gained and 6 lost GT
boxes; carry versus frozen has 27 common, 40 gained and 16 lost; carry versus
dual has 60 common, 7 gained and 11 lost.  The diagnostic uses the same 610 GT
boxes and must not be confused with matched-reference-ID support.

This follow-up was not blind: the single-detector DSEC labels and results were
already visible.  `AMENDMENT_DUAL_CARRY.json` records that exposure before the
dual/carry predictions and binds the pre-existing weights and selection code.
No DSEC result changed the method.  All 238 eligible label ticks were processed
causally so scored ticks had their immediately preceding tick as carry history;
only the original 160 timestamps were scored.  The first eligible tick was a
declared sequence reset with empty carry.

The sequence contains only pedestrian (`class_id=0`) and car (`class_id=2`)
rows.  The all-class population therefore comprises 160 pedestrian and 450 car
boxes on the selected timestamps.

Mean CPU time was 35.15 ms for HDF5 window extraction plus rasterization and
11.56 ms for detector inference.  These isolated measurements exclude archive
reading, download, startup and metric calculation.

## Interpretation and limits

This is a severe domain shift: eAP and DSEC use different event sensors,
acquisition platforms, viewpoints, traffic distributions, event-rate regimes
and native resolutions.  The model was trained for a fixed 1280x720 eAP canvas;
the preregistered aspect-preserving transport leaves horizontal padding and
does not recalibrate event density.  The negative result may therefore combine
representation, scale, viewpoint and event-statistics mismatch.

Only one DSEC sequence was screened and no confidence interval is reported.
DSEC-Detection labels were originally produced by image tracking and manually
corrected, so they are not independent raw human detections at every event
instant.  The run is localization-only: no TTC targets, tracker, teacher,
normalizer fit or TTC calibrator were used.

The dual/carry follow-up additionally uses the frozen augmented detector, which
was trained on the same twelve eAP pilot identities with the preregistered
geometric augmentation and last-epoch policy.  Its gains are still small in
absolute terms, and the carry ordering is worse than dual 16+16 on the primary
IoU-0.5 recall metric.

Raw DSEC files remain on `E:` and are not added to Git.  `RECEIPT.json` records
their sizes, SHA-256 hashes, official sources, license, the extraction warning,
and the exact reproduction command.
