#!/usr/bin/env bash
set -euo pipefail

: "${PHASE_TTC_CODE_ROOT:?set PHASE_TTC_CODE_ROOT to the extracted code bundle}"
: "${PHASE_TTC_RUN_ROOT:?set PHASE_TTC_RUN_ROOT to an absent or empty output root}"

cd "$PHASE_TTC_CODE_ROOT"
python -m scripts.runpod_pilot.run_batch \
  --code-root "$PHASE_TTC_CODE_ROOT" \
  --run-root "$PHASE_TTC_RUN_ROOT" \
  "$@"
