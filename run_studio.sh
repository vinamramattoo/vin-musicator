#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export HF_HOME="$PROJECT_DIR/models/hf_cache"
export HF_HUB_CACHE="$PROJECT_DIR/models/hf_cache/hub"
export TORCH_HOME="$PROJECT_DIR/models/torch_cache"
export UV_CACHE_DIR="$PROJECT_DIR/.cache/uv"
export PIP_CACHE_DIR="$PROJECT_DIR/.cache/pip"
export TOKENIZERS_PARALLELISM="false"
export MLX_ENABLE_TF32="0"

exec "$PROJECT_DIR/.venv/bin/streamlit" run "$PROJECT_DIR/app.py" --server.fileWatcherType none "$@"
