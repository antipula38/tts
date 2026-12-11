#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12 .venv
fi
.venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Use Python 3.12 for .venv.")'

if [[ "$(uname -s)" == Linux ]]; then
    uv pip install --python .venv/bin/python --torch-backend=cpu -r requirements.txt
else
    uv pip install --python .venv/bin/python -r requirements.txt
fi
