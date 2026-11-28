#!/usr/bin/env bash
set -euo pipefail

ARCHIVE="${1:?pass the WSL path to the code archive}"
SMOKE_ROOT="$(mktemp -d /tmp/phase-ttc-code-smoke.XXXXXX)"
tar -xzf "$ARCHIVE" -C "$SMOKE_ROOT"
CODE_ROOT="$SMOKE_ROOT/phase_ttc_runpod_pilot_code"
cd "$CODE_ROOT"
python3 -m compileall -q scripts operational src
python3 - <<'PY'
from pathlib import Path

from scripts.runpod_pilot.preflight import verify_manifest

print(f"manifest_members={verify_manifest(Path.cwd())}")
PY
test -f operational/outer_comparator_preflight/p_rgb_linux.py
test -f operational/outer_comparator_preflight/garl_p_epoch.py
printf 'WSL_SMOKE_PASS '
python3 --version
printf 'smoke_root=%s\n' "$SMOKE_ROOT"
