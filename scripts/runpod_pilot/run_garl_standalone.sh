#!/usr/bin/env bash
set -euo pipefail

export PHASE_TTC_CODE_ROOT="${PHASE_TTC_CODE_ROOT:-/workspace/phase-ttc-code}"
export PHASE_TTC_ENV_ROOT="${PHASE_TTC_ENV_ROOT:-/workspace/env/phase-ttc-py311}"
export PHASE_TTC_GARL_DATA_ROOT="${PHASE_TTC_GARL_DATA_ROOT:-/workspace/phase-ttc/garl}"
export PHASE_TTC_GARL_RELEASE_ROOT="${PHASE_TTC_GARL_RELEASE_ROOT:-/workspace/garl-release}"
export PHASE_TTC_RUN_ROOT="${PHASE_TTC_RUN_ROOT:-/workspace/phase-ttc/runs/garl_p}"
: "${PHASE_TTC_NVME_ROOT:?set PHASE_TTC_NVME_ROOT to the GPU Pod local scratch root}"

export PATH="$PHASE_TTC_ENV_ROOT/bin:$PATH"
export PYTHONPATH="$PHASE_TTC_CODE_ROOT/src:$PHASE_TTC_CODE_ROOT:$PHASE_TTC_GARL_RELEASE_ROOT"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=7
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8

cd "$PHASE_TTC_CODE_ROOT"
exec "$PHASE_TTC_ENV_ROOT/bin/python" -m scripts.runpod_pilot.run_batch \
  --code-root "$PHASE_TTC_CODE_ROOT" \
  --run-root "$PHASE_TTC_RUN_ROOT" \
  --skip-r-a5
