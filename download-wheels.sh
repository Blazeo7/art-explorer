#!/usr/bin/env bash
# Download all dependencies into ./wheels for an offline ./install.sh on another machine.
# Usage: ./download-wheels.sh [python-version]   (default 3.14, target: Linux x86-64)
set -euo pipefail
cd "$(dirname "$0")"

VERSION="${1:-3.14}"
PIP=(python3 -m pip)
[ -x env/bin/python ] && PIP=(env/bin/python -m pip)

# pip does not expand manylinux tags on its own, and PyQt6-sip only ships manylinux_2_5 wheels.
"${PIP[@]}" download -d wheels --only-binary=:all: --python-version "$VERSION" \
    --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_5_x86_64 \
    numpy PyQt6 pyqtgraph PyYAML pytest pip "setuptools>=61"
