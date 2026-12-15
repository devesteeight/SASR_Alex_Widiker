#!/usr/bin/env bash
# macOS / Linux: sets up the virtual environment (first time only), starts the demo and opens
# http://localhost:8501 in the browser. Ctrl+C stops the demo.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  python3.11 -m venv .venv 2>/dev/null || python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
fi
(sleep 6 && .venv/bin/python -m webbrowser http://localhost:8501 >/dev/null 2>&1) &
.venv/bin/python -m streamlit run app.py
