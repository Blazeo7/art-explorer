#!/usr/bin/env bash
# Start the ART Explorer GUI (run ./install.sh first).
set -euo pipefail
cd "$(dirname "$0")"
[ -x env/bin/python ] || { echo "Run ./install.sh first." >&2; exit 1; }

# Ubuntu's Wayland desktop lacks the extra X11 libraries Qt's xcb plugin needs
# (libxcb-cursor0, ...), so prefer native Wayland and fall back to X11.
if [ -z "${QT_QPA_PLATFORM:-}" ] && [ -n "${WAYLAND_DISPLAY:-}" ]; then
    export QT_QPA_PLATFORM="wayland;xcb"
fi
exec env/bin/python -m gui.main "$@"
