#!/usr/bin/env bash
set -euo pipefail

: "${PHASE_TTC_CODE_ROOT:?set PHASE_TTC_CODE_ROOT to the extracted code bundle}"
: "${PHASE_TTC_DATA_BUNDLE_ROOT:?set PHASE_TTC_DATA_BUNDLE_ROOT to the separately staged WP5 data bundle}"
: "${PHASE_TTC_RUN_ROOT:?set PHASE_TTC_RUN_ROOT to an empty output root}"

cd "$PHASE_TTC_CODE_ROOT"
PATH_MAP_RECEIPT="${PHASE_TTC_PATH_MAP_RECEIPT:-$PHASE_TTC_DATA_BUNDLE_ROOT/PATH_MAP_RECEIPT.json}"
TRAINING_PROTOCOL="${PHASE_TTC_TRAINING_PROTOCOL:-$PHASE_TTC_DATA_BUNDLE_ROOT/metadata/TRAINING_PROTOCOL.json}"
python -m operational.outer_comparator_preflight.p_rgb_linux run-r-a5 \
  --bundle-root "$PHASE_TTC_DATA_BUNDLE_ROOT" \
  --path-map-receipt "$PATH_MAP_RECEIPT" \
  --protocol docs/sota_20261121/matched_outer/PROTOCOL.json \
  --recipe configs/rgb_port/producers.json \
  --authority "$TRAINING_PROTOCOL" \
  --parity-receipt docs/sota_20261121/outer_comparator_preflight/R_A5_HISTORICAL_STEP_PARITY.json \
  --output-dir "$PHASE_TTC_RUN_ROOT/r_a5_outer0_inner1_epoch1" \
  --outer-fold 0 \
  --inner-validation-fold 1
