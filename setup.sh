#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -m venv .venv-yolo
source .venv-yolo/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126

echo "Done! Activate with: source .venv-yolo/bin/activate"
