#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

bash portable/setup_linux.sh
. .venv/bin/activate
python -m pip install -r portable/requirements-train-lock.txt
python -m pip install -e . --no-deps
python -c "import torch; print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
python -m unittest tests.test_sac tests.test_pinn
echo "Training environment ready (CPU torch)."
