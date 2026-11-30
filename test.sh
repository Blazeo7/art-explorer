#!/usr/bin/env bash
# Run the test suite headless (run ./install.sh first).
set -euo pipefail
cd "$(dirname "$0")"
[ -x env/bin/python ] || { echo "Run ./install.sh first." >&2; exit 1; }
QT_QPA_PLATFORM=offscreen exec env/bin/python -m pytest "$@"
