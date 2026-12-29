#!/usr/bin/env bash
# Creates a local virtual environment and installs the project's
# dependencies into it, so local work doesn't touch system Python
# (which is what most of this project's own sandbox development has
# been doing until now -- fine for a throwaway container, not for a
# normal machine). Not used on Kaggle: Kaggle notebooks run in their
# own disposable container, so the notebooks install with plain `pip`.
#
# Usage:
#   bash scripts/setup_venv.sh
#   source .venv/bin/activate
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "Virtual environment ready at .venv/ -- activate with: source .venv/bin/activate"
