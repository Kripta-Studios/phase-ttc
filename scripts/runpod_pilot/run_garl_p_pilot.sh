#!/usr/bin/env bash
set -euo pipefail

: "${PHASE_TTC_CODE_ROOT:?set PHASE_TTC_CODE_ROOT to the extracted code bundle}"
: "${PHASE_TTC_GARL_DATA_ROOT:?set PHASE_TTC_GARL_DATA_ROOT to the separately staged WP3 data bundle}"
: "${PHASE_TTC_GARL_RELEASE_ROOT:?set PHASE_TTC_GARL_RELEASE_ROOT to Garl-TTC commit 256661...}"
: "${PHASE_TTC_RUN_ROOT:?set PHASE_TTC_RUN_ROOT to an empty output root}"

cd "$PHASE_TTC_CODE_ROOT"
python -m operational.outer_comparator_preflight.garl_p_epoch \
  --release-root "$PHASE_TTC_GARL_RELEASE_ROOT" \
  --cache-manifest "$PHASE_TTC_GARL_DATA_ROOT/manifest.json" \
  --output-dir "$PHASE_TTC_RUN_ROOT/garl_p_outer0_inner1_epoch1" \
  --seed 7 \
  --batch-size 128 \
  --expected-gpu 4090
