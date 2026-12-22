#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN=""
for cand in \
    "$SCRIPT_DIR/.venv/bin/python" \
    "$HOME/miniconda3/bin/python3" \
    "$HOME/anaconda3/bin/python3" \
    "$HOME/miniforge3/bin/python3" \
    "$(command -v python3 || true)"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then
        if "$cand" -c "import streamlit, moth_omics" >/dev/null 2>&1; then
            PYTHON_BIN="$cand"
            break
        fi
    fi
done

if [ -z "$PYTHON_BIN" ]; then
    echo "Could not find a python3 environment with 'streamlit' and 'moth_omics' installed."
    echo "Activate your conda/venv environment and run: pip install -e . && moth-ui"
    read -n 1 -s -r -p "Press any key to close..."
    exit 1
fi

echo "Starting MOTH Workbench from $SCRIPT_DIR using $PYTHON_BIN ..."
exec "$PYTHON_BIN" -m streamlit run "$SCRIPT_DIR/moth_omics/app.py" --server.headless=false "$@"
