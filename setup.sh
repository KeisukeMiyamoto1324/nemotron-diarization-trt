#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv venv
venv/bin/python -m pip install 'torch==2.11.0+cu129' --extra-index-url https://download.pytorch.org/whl/cu129
venv/bin/python -m pip install -e "${1:-.}"
