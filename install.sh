#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export UV_CACHE_DIR="$PROJECT_DIR/.cache/uv"
export UV_LINK_MODE="copy"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found — installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -d "$PROJECT_DIR/.venv" ]; then
  echo "Creating .venv (Python 3.12)..."
  uv venv --python 3.12 "$PROJECT_DIR/.venv"
fi

echo "Installing base requirements..."
uv pip install --python "$PROJECT_DIR/.venv/bin/python" -r "$PROJECT_DIR/requirements.txt"

echo ""
echo "Done. Start the app with:"
echo "  ./run_studio.sh"
echo "Then open Setup & System in the UI to install your hardware backend and download models."
