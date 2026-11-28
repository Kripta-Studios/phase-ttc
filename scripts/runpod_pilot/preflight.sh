#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="${1:-$(pwd)}"
cd "$BUNDLE_ROOT"
python -m scripts.runpod_pilot.preflight --bundle-root "$BUNDLE_ROOT" "${@:2}"
