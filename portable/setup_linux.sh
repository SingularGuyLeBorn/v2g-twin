#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r portable/requirements-runtime-lock.txt
python -m pip install -e . --no-deps
python -c "import sys,numpy,matplotlib; print(sys.version); print('numpy',numpy.__version__,'matplotlib',matplotlib.__version__)"
python -m unittest discover -s tests
echo "Runtime environment ready. Run . .venv/bin/activate && python -m v2g"
