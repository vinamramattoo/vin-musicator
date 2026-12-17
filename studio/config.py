"""Centralized path and environment configuration for Vin-Musicator.

All caches, models, virtual environments, and outputs are kept strictly inside
the project directory so no external home/system cache directories are used.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"
HF_CACHE_DIR = MODELS_DIR / "hf_cache"
YUE2_MODEL_DIR = MODELS_DIR / "YuE2-3B"
YUE2_VAE_DIR = MODELS_DIR / "YuE2-Vae"
MLX_YUE2_MODEL_DIR = MODELS_DIR / "mlx-Yue2-3B"
INSTRUMENTAL_LORA_PATH = MODELS_DIR / "loras" / "ar_lora_inst_v3abc.bf16.safetensors"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
LIBRARY_DIR = PROJECT_DIR / "library"

# Force all Hugging Face / PyTorch / MLX / uv caches inside the project directory
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch_cache"))
os.environ.setdefault("UV_CACHE_DIR", str(PROJECT_DIR / ".cache" / "uv"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MLX_ENABLE_TF32", "0")


def ensure_dirs() -> None:
    """Create required project directories if they do not exist."""
    for path in (MODELS_DIR, HF_CACHE_DIR, OUTPUTS_DIR, LIBRARY_DIR):
        path.mkdir(parents=True, exist_ok=True)
