# Integrated carry + concordance: independent evaluation protocol

## Decision before scoring

No confirmatory cohort is admitted on 2026-11-29. The checked-in
`COHORT_MANIFEST.json` is an explicit blocked record, not an empty reserved cohort.
No reserve/test label, truth file, annotation table, or held-out score was opened to
reach this decision, and no metric was calculated.

The exact blocker is population independence, not model runtime. eAP TRAIN40/dev32
fed detector, RGB, TTC or rule development; eAP Test12 has two inspected official
scores; all EvTTC Dev32 recordings have prior score inspection; the separate EvTTC
Benchmark10/434 population has already been adapted and scored locally; FCWD was used
repeatedly for development. AV2 has a technically suitable sensor contract, but its
public log UUID is not an audited physical-session grouping. Boreas supplies only one
physical session. nuPlan and TSTTC are not currently accessible under a complete
authorized contract. None may be renamed an independent confirmation cohort.

## Activation and frozen population

Before any prediction, a replacement manifest must have schema
`phase_ttc_integrated_carry_concordance_cohort_v1`, status
`RESERVED_TARGET_BLIND`, and a nonempty row list. It must enumerate detector and RGB
training ancestry and exclude every overlapping `acquisition_group_id`. There must be
at least 64 independently acquired groups under the current precision plan; correlated
frames or clips do not count as groups.

Every row has exactly these target-free fields:

`cohort_id`, `acquisition_group_id`, `sequence_id`, `query_id`,
`query_timestamp_us`, `sensor_frame_timestamp_us`, `rgb_source_id`, `rgb_sha256`,
`event_source_id`, `event_sha256`, `calibration_source_id`, and
`calibration_sha256`.

Target, truth, label and annotation fields or paths are forbidden. The sensor frame
must satisfy `sensor_frame_timestamp_us <= query_timestamp_us`. RGB, events and
calibration are identified and hashed per row. The completed manifest and this
protocol, producer, evaluator, detector/tracker, learned RGB and concordance runtime
are frozen by SHA-256 before inference.

## Bridge output and blind seal

The live bridge emits one row for every manifest key
`(cohort_id, sequence_id, query_id)` and no unknown or duplicate rows. Its exact fields
are defined by `operational.integrated_carry_concordance.blind_evaluator` and include
capture/availability clocks, carried box, track ID, concordance features and decision,
and paired control/candidate TTC outputs. Successful causal rows satisfy
`capture_us <= available_us <= query_timestamp_us`. A failed row retains its identity,
has an explicit reason, and carries no TTC output.

`seal_predictions` verifies cohort completeness, identities, hashes, clocks, finite
features and the absence of target-like fields. It serializes canonical JSON and
creates a dependency-bound receipt while `targets_accessed=false`. Internal dev20
replays may test this interface, but remain development-exposed engineering QA and
cannot populate this manifest.

## One-shot scoring

Only a separate scorer may open a truth document after the prediction seal exists.
`score_sealed` rejects altered dependencies, duplicate keys, missing rows, extra rows,
nonfinite truth and acquisition-group disagreement. The primary contrast is candidate
minus control macro relative absolute error, with each independent acquisition group
weighted equally and a 10,000-replicate group-cluster bootstrap (seed 20261129).
Macro MAE, offered population, common scored support and explicit operational failures
are secondary outputs. Frames are never bootstrapped as independent observations.

Any model, rule, threshold, population or code change after truth access converts the
run to development and requires a new untouched cohort.
