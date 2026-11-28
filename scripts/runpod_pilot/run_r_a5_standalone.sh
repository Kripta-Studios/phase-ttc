#!/usr/bin/env bash
set -euo pipefail

CODE_ROOT="${PHASE_TTC_CODE_ROOT:-/workspace/phase-ttc-code}"
ENV_ROOT="${PHASE_TTC_ENV_ROOT:-/workspace/env/phase-ttc-py311}"
SOURCE_BUNDLE="${PHASE_TTC_DATA_BUNDLE_ROOT:-/workspace/r_a5_bundle}"
RUN_ROOT="${PHASE_TTC_RUN_ROOT:-/workspace/phase-ttc/runs/r_a5}"
: "${PHASE_TTC_NVME_ROOT:?set PHASE_TTC_NVME_ROOT to the GPU Pod local scratch root}"

export PATH="$ENV_ROOT/bin:$PATH"
export PYTHONPATH="$CODE_ROOT/src:$CODE_ROOT"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=7
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8

exec "$ENV_ROOT/bin/python" -m scripts.runpod_pilot.run_r_a5_standalone \
  --code-root "$CODE_ROOT" \
  --source-bundle "$SOURCE_BUNDLE" \
  --nvme-root "$PHASE_TTC_NVME_ROOT" \
  --run-root "$RUN_ROOT"
