#!/usr/bin/env bash
# Install ART Explorer into a local virtualenv (./env). No administrator rights needed.
# Works on a stock Ubuntu where python3-venv / python3-pip are not installed: the venv is
# created without pip and pip is bootstrapped. If ./wheels exists, everything is installed
# from it offline; otherwise packages are downloaded from PyPI.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
    || { echo "Python 3.10 or newer is required." >&2; exit 1; }

PIP_SOURCE=()
if [ -d wheels ]; then
    echo "Installing offline from ./wheels"
    PIP_SOURCE=(--no-index --find-links "$PWD/wheels")
fi

if [ ! -x env/bin/python ]; then
    echo "Creating virtualenv in ./env"
    if ! "$PYTHON" -m venv env >/dev/null 2>&1; then
        rm -rf env
        "$PYTHON" -m venv --without-pip env
    fi
fi

if ! env/bin/python -m pip --version >/dev/null 2>&1; then
    echo "Bootstrapping pip"
    if [ -d wheels ]; then
        PIP_WHEEL=$(ls wheels/pip-*.whl | head -n 1)
        env/bin/python "$PIP_WHEEL/pip" install --quiet "${PIP_SOURCE[@]}" pip
    else
        env/bin/python - <<'EOF'
import runpy, sys, tempfile, urllib.request
path = tempfile.mktemp(suffix=".py")
urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", path)
sys.argv = [path, "--quiet"]
runpy.run_path(path, run_name="__main__")
EOF
    fi
fi

echo "Installing dependencies (numpy, PyQt6, pyqtgraph, pytest)"
env/bin/python -m pip install --quiet --disable-pip-version-check "${PIP_SOURCE[@]}" -e '.[dev]'
echo "Done. Start the application with ./run.sh, run the tests with ./test.sh"
