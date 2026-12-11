"""Hardware profile detection, package optimization, and setup manager."""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

from .config import (
    HF_CACHE_DIR,
    LIBRARY_DIR,
    MLX_YUE2_MODEL_DIR,
    PROJECT_DIR,
    YUE2_MODEL_DIR,
    YUE2_VAE_DIR,
    ensure_dirs,
)

PROFILE_FILE = LIBRARY_DIR / "device_profile.json"

PROFILES: dict[str, dict[str, Any]] = {
    "apple_silicon": {
        "label": "Apple Silicon (M1–M5, MLX)",
        "backend": "mlx",
        "description": "Torch-free native Metal/MLX runtime with 8-bit AR quantization (~2.66 GB, 3-5x faster).",
        "install_packages": [
            "mlx==0.32.2",
            "mlx-lm==0.31.3",
            # lyric timing (mlx-whisper itself is installed without its torch dependency)
            "numba==0.68.1",
            "scipy==1.18.1",
            "more-itertools==11.2.1",
            "transformers==5.10.4",
            "safetensors==0.7.0",
            "tiktoken==0.12.0",
            "numpy==2.2.6",
            "soundfile==0.13.1",
            "psutil==7.2.2",
            "huggingface-hub",
            "streamlit",
        ],
        "remove_packages": ["torch", "accelerate", "yue2-infer"],
        "repo_url": "https://github.com/vanch007/mlx-Yue.git",
        "repo_dir": "mlx-Yue",
        "hf_models": [("vanch007/mlx-Yue2-3B", str(MLX_YUE2_MODEL_DIR))],
    },
    "nvidia_cuda": {
        "label": "NVIDIA GPU (CUDA)",
        "backend": "torch",
        "description": "PyTorch CUDA BF16 runtime for NVIDIA GPUs (Linux/Windows).",
        "install_packages": [
            "torch==2.10.0",
            "transformers==4.57.6",
            "huggingface-hub==0.36.2",
            "safetensors==0.7.0",
            "tiktoken==0.12.0",
            "numpy==2.2.6",
            "soundfile==0.13.1",
            "accelerate==1.13.0",
            "streamlit",
        ],
        "remove_packages": ["mlx", "mlx-lm", "mlx-metal", "mlx-yue"],
        "repo_url": "https://github.com/multimodal-art-projection/YuE.git",
        "repo_dir": "YuE",
        "hf_models": [
            ("m-a-p/YuE2-3B", str(YUE2_MODEL_DIR)),
            ("m-a-p/YuE2-Vae", str(YUE2_VAE_DIR)),
        ],
    },
    "intel_xpu": {
        "label": "Intel Arc / Battlemage (XPU)",
        "backend": "torch",
        "description": "PyTorch XPU runtime for Intel discrete/integrated GPUs.",
        "install_packages": [
            "torch==2.10.0+xpu",
            "triton-xpu==3.6.0",
            "transformers==4.57.6",
            "huggingface-hub==0.36.2",
            "safetensors==0.7.0",
            "tiktoken==0.12.0",
            "numpy==2.2.6",
            "soundfile==0.13.1",
            "accelerate==1.13.0",
            "streamlit",
        ],
        "remove_packages": ["mlx", "mlx-lm", "mlx-metal", "mlx-yue"],
        "repo_url": "https://github.com/multimodal-art-projection/YuE.git",
        "repo_dir": "YuE",
        "hf_models": [
            ("m-a-p/YuE2-3B", str(YUE2_MODEL_DIR)),
            ("m-a-p/YuE2-Vae", str(YUE2_VAE_DIR)),
        ],
    },
    "cpu_x86": {
        "label": "CPU / x86_64 / Intel Mac",
        "backend": "torch",
        "description": "CPU-only PyTorch runtime for x86_64 or Intel Macs.",
        "install_packages": [
            "torch==2.14.1" if sys.platform == "darwin" else "torch==2.10.0",
            "transformers==4.57.6",
            "huggingface-hub==0.36.2",
            "safetensors==0.7.0",
            "tiktoken==0.12.0",
            "numpy==2.2.6",
            "soundfile==0.13.1",
            "accelerate==1.13.0",
            "streamlit",
        ],
        "remove_packages": ["mlx", "mlx-lm", "mlx-metal", "mlx-yue"],
        "repo_url": "https://github.com/multimodal-art-projection/YuE.git",
        "repo_dir": "YuE",
        "hf_models": [
            ("m-a-p/YuE2-3B", str(YUE2_MODEL_DIR)),
            ("m-a-p/YuE2-Vae", str(YUE2_VAE_DIR)),
        ],
    },
}


def detect_recommended_profile() -> str:
    sys_name = platform.system()
    arch = platform.machine().lower()
    if sys_name == "Darwin" and arch == "arm64":
        return "apple_silicon"
    if shutil.which("nvidia-smi"):
        return "nvidia_cuda"
    return "cpu_x86"


def get_active_profile() -> str:
    ensure_dirs()
    if PROFILE_FILE.is_file():
        try:
            data = json.loads(PROFILE_FILE.read_text(encoding="utf-8"))
            pid = data.get("profile")
            if pid in PROFILES:
                return pid
        except (json.JSONDecodeError, OSError):
            pass
    return detect_recommended_profile()


def save_active_profile(profile_id: str) -> None:
    if profile_id not in PROFILES:
        raise ValueError(f"Unknown profile: {profile_id}")
    ensure_dirs()
    PROFILE_FILE.write_text(json.dumps({"profile": profile_id}, indent=2), encoding="utf-8")


def _clean_apple_double(directory: Path) -> None:
    if not directory.is_dir():
        return
    for p in directory.rglob("._*"):
        try:
            p.unlink()
        except OSError:
            pass


def apply_profile(
    profile_id: str,
    *,
    prune_unused_models: bool = True,
    on_log: Callable[[str], None] | None = None,
) -> None:
    """Install optimized packages for the chosen device profile and prune unused ones."""
    if profile_id not in PROFILES:
        raise ValueError(f"Unknown profile: {profile_id}")
    spec = PROFILES[profile_id]
    uv_bin = shutil.which("uv")
    if not uv_bin:
        raise RuntimeError("uv package manager not found in PATH.")

    env = os.environ.copy()
    env["UV_CACHE_DIR"] = str(PROJECT_DIR / ".cache" / "uv")
    env["UV_LINK_MODE"] = "copy"
    env["HF_HOME"] = str(HF_CACHE_DIR)
    py_exe = str(PROJECT_DIR / ".venv" / "bin" / "python")

    def log(msg: str) -> None:
        if on_log:
            on_log(msg)

    # 1. Remove unused packages
    if spec["remove_packages"]:
        log(f"Removing unused packages: {', '.join(spec['remove_packages'])}...")
        subprocess.run(
            [uv_bin, "pip", "uninstall", "--python", py_exe, *spec["remove_packages"]],
            env=env,
            capture_output=True,
            text=True,
        )

    # 2. Install profile packages
    log(f"Installing {spec['label']} packages via uv...")
    cmd = [uv_bin, "pip", "install", "--python", py_exe, *spec["install_packages"]]
    if profile_id == "intel_xpu":
        cmd.extend(["--extra-index-url", "https://download.pytorch.org/whl/xpu"])
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"uv install failed:\n{proc.stderr}")

    # 3. Clone & wire backend repo if missing
    repo_path = PROJECT_DIR / spec["repo_dir"]
    if not repo_path.is_dir():
        log(f"Cloning {spec['repo_url']}...")
        subprocess.run(["git", "clone", spec["repo_url"], str(repo_path)], check=True)

    if profile_id == "apple_silicon":
        log("Installing lyric timing (mlx-whisper)...")
        subprocess.run(
            [uv_bin, "pip", "install", "--python", py_exe, "--no-deps", "mlx-whisper==0.4.3"],
            env=env,
            check=True,
            capture_output=True,
        )
        log("Installing mlx-yue runtime...")
        subprocess.run(
            [uv_bin, "pip", "install", "--python", py_exe, "--no-deps", str(repo_path)],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        pth = PROJECT_DIR / ".venv" / "lib" / "python3.12" / "site-packages" / "yue2.pth"
        pth.write_text(str(repo_path / "src") + "\n", encoding="utf-8")

    # 4. Download models if missing
    for repo_id, local_dir in spec["hf_models"]:
        target = Path(local_dir)
        if not (target / "config.json").is_file() and not (target / "conversion.json").is_file():
            log(f"Downloading {repo_id} into {target.name}...")
            subprocess.run(
                [
                    py_exe,
                    "-c",
                    f"from huggingface_hub import snapshot_download; snapshot_download({repo_id!r}, local_dir={str(target)!r})",
                ],
                env=env,
                check=True,
            )
            if profile_id == "apple_silicon":
                shutil.rmtree(target / ".cache", ignore_errors=True)
                (target / ".gitattributes").unlink(missing_ok=True)
                vae_sub = target / "vae"
                if vae_sub.is_dir():
                    vae_dst = target.parent / "mlx-Yue2-Vae"
                    shutil.rmtree(vae_dst, ignore_errors=True)
                    vae_sub.rename(vae_dst)

    # 5. Optionally prune unused models/repos
    if prune_unused_models:
        if profile_id == "apple_silicon":
            for unused in (YUE2_MODEL_DIR, YUE2_VAE_DIR, PROJECT_DIR / "YuE"):
                if unused.exists():
                    log(f"Removing unused {unused.name}...")
                    shutil.rmtree(unused, ignore_errors=True)
        else:
            for unused in (MLX_YUE2_MODEL_DIR, PROJECT_DIR / "mlx-Yue"):
                if unused.exists():
                    log(f"Removing unused {unused.name}...")
                    shutil.rmtree(unused, ignore_errors=True)

    _clean_apple_double(PROJECT_DIR / ".venv")
    _clean_apple_double(PROJECT_DIR / "models")
    save_active_profile(profile_id)
    log("Setup complete! Restart the app to use the updated runtime.")
