"""YuE2 inference engine wrapper for Streamlit Studio."""
from __future__ import annotations

import gc
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

import torch

from .config import (
    HF_CACHE_DIR,
    OUTPUTS_DIR,
    YUE2_MODEL_DIR,
    YUE2_VAE_DIR,
    ensure_dirs,
)
from .library import slugify


def models_present() -> dict[str, bool]:
    """Check whether local YuE2-3B and YuE2-Vae weights exist."""
    return {
        "yue2_3b": (YUE2_MODEL_DIR / "config.json").is_file()
        and (YUE2_MODEL_DIR / "qwen.tiktoken").is_file(),
        "yue2_vae": (YUE2_VAE_DIR / "config.json").is_file(),
    }


def get_system_info() -> dict[str, Any]:
    """Return hardware and model readiness info."""
    mps = bool(torch.backends.mps.is_available())
    cuda = bool(torch.cuda.is_available())
    return {
        "torch_version": torch.__version__,
        "mps_available": mps,
        "cuda_available": cuda,
        "default_device": "cuda" if cuda else ("mps" if mps else "cpu"),
        "models": models_present(),
        "model_dir": str(YUE2_MODEL_DIR),
        "vae_dir": str(YUE2_VAE_DIR),
        "hf_cache_dir": str(HF_CACHE_DIR),
    }


def _clean_apple_double(directory: Path) -> None:
    """Remove macOS exFAT AppleDouble (._*) files that break safetensors/hash checks."""
    if not directory.is_dir():
        return
    for p in directory.rglob("._*"):
        try:
            p.unlink()
        except OSError:
            pass


def release_memory() -> None:
    """Trigger garbage collection and clear accelerator cache."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class StudioEngine:
    """Manages a single cached YuE2Pipeline instance."""

    def __init__(self) -> None:
        self._pipe = None
        self._pipe_key: tuple[str, bool, float] | None = None

    def get_pipeline(
        self,
        *,
        device: str = "auto",
        low_vram: bool = True,
        memory_budget_gib: float = 12.0,
    ):
        from yue2 import YuE2Pipeline

        key = (device, low_vram, float(memory_budget_gib))
        if self._pipe is not None and self._pipe_key == key:
            return self._pipe

        self.unload()
        status = models_present()
        if not (status["yue2_3b"] and status["yue2_vae"]):
            raise FileNotFoundError(
                "Local YuE2 models not found in models/YuE2-3B and models/YuE2-Vae."
            )

        _clean_apple_double(YUE2_MODEL_DIR)
        _clean_apple_double(YUE2_VAE_DIR)

        self._pipe = YuE2Pipeline.from_pretrained(
            str(YUE2_MODEL_DIR),
            vae=str(YUE2_VAE_DIR),
            local_files_only=True,
            cache_dir=str(HF_CACHE_DIR),
            device=device,
            low_vram=low_vram,
            memory_budget_gib=memory_budget_gib,
            progress=False,
        )
        self._pipe_key = key
        return self._pipe

    def unload(self) -> None:
        if self._pipe is not None:
            try:
                self._pipe.close()
            except Exception:
                pass
            self._pipe = None
            self._pipe_key = None
        release_memory()

    def plan_score(
        self,
        *,
        style: str,
        lyrics: str,
        cot: str = "full",
        abc: str | None = None,
        seed: int | None = None,
        cfg_scale: float | None = None,
        device: str = "auto",
        low_vram: bool = True,
        memory_budget_gib: float = 12.0,
        on_stage: Callable[[str, float], None] | None = None,
    ) -> dict[str, Any]:
        import time

        t0 = time.perf_counter()
        if on_stage:
            if self._pipe is None:
                on_stage("Loading YuE2-3B & YuE2-Vae into memory (first run takes ~15-30s)...", 0.05)
            else:
                on_stage("Preparing YuE2 planner...", 0.08)

        pipe = self.get_pipeline(
            device=device, low_vram=low_vram, memory_budget_gib=memory_budget_gib
        )
        kwargs: dict[str, Any] = {"style": style, "lyrics": lyrics, "cot": cot}
        if abc and abc.strip():
            kwargs["abc"] = abc
        if seed is not None:
            kwargs["seed"] = int(seed)
        if cfg_scale is not None:
            kwargs["cfg_scale"] = float(cfg_scale)

        state = {"count": 0, "gen_t0": None}

        def _on_token(_phase: str, _tok: int) -> None:
            if state["gen_t0"] is None:
                state["gen_t0"] = time.perf_counter()
            state["count"] += 1
            if on_stage and (state["count"] == 1 or state["count"] % 10 == 0):
                dt = max(time.perf_counter() - state["gen_t0"], 0.01)
                tps = state["count"] / dt
                elapsed = int(time.perf_counter() - t0)
                # Typical ABC score is ~350-600 tokens
                approx = min(0.95, 0.12 + 0.83 * (state["count"] / 600.0))
                on_stage(
                    f"Planning ABC melody & chords: {state['count']} tokens ({tps:.1f} tok/s · {elapsed}s elapsed)",
                    approx,
                )

        if on_stage:
            on_stage("Loading model weights onto Apple MPS & starting ABC score planner...", 0.10)

        plan = pipe.plan(on_token=_on_token, **kwargs)
        release_memory()
        if on_stage:
            on_stage("ABC score plan ready!", 1.0)
        return {
            "abc": plan.abc or "",
            "truncated": plan.truncated,
            "timing": plan.timing,
        }

    def generate_song(
        self,
        *,
        title: str,
        style: str,
        lyrics: str,
        cot: str = "full",
        abc: str | None = None,
        seed: int | None = None,
        cfg_scale: float | None = None,
        max_new_tokens: int | None = None,
        device: str = "auto",
        low_vram: bool = True,
        memory_budget_gib: float = 12.0,
        output_subdir: str | None = None,
        on_stage: Callable[[str, float], None] | None = None,
    ) -> dict[str, Any]:
        import time

        ensure_dirs()
        t0 = time.perf_counter()
        if on_stage:
            if self._pipe is None:
                on_stage("Loading YuE2-3B & YuE2-Vae into memory (first run takes ~15-30s)...", 0.02)
            else:
                on_stage("Preparing YuE2 pipeline...", 0.04)

        pipe = self.get_pipeline(
            device=device, low_vram=low_vram, memory_budget_gib=memory_budget_gib
        )

        kwargs: dict[str, Any] = {"style": style, "lyrics": lyrics, "cot": cot}
        if abc and abc.strip():
            kwargs["abc"] = abc
        if seed is not None:
            kwargs["seed"] = int(seed)
        if cfg_scale is not None:
            kwargs["cfg_scale"] = float(cfg_scale)
        sem_cap = int(max_new_tokens) if (max_new_tokens is not None and max_new_tokens > 0) else 4500
        if max_new_tokens is not None and max_new_tokens > 0:
            kwargs["semantic_sampling"] = {"max_tokens": int(max_new_tokens)}

        token_state = {"abc": 0, "semantic": 0, "phase_t0": None, "last_phase": None}

        def _on_token(phase: str, _tok: int) -> None:
            now = time.perf_counter()
            if token_state["last_phase"] != phase:
                token_state["last_phase"] = phase
                token_state["phase_t0"] = now
            token_state[phase] = token_state.get(phase, 0) + 1
            count = token_state[phase]

            if on_stage and (count == 1 or count % 15 == 0):
                dt = max(now - (token_state["phase_t0"] or now), 0.01)
                tps = count / dt
                elapsed = int(now - t0)
                if phase == "abc":
                    approx = min(0.20, 0.05 + 0.15 * (count / 600.0))
                    on_stage(
                        f"[Stage 1/4] Composing ABC melody & chords: {count} tokens ({tps:.1f} tok/s · {elapsed}s)",
                        approx,
                    )
                else:
                    approx = min(0.64, 0.20 + 0.44 * (count / sem_cap))
                    on_stage(
                        f"[Stage 2/4] Generating music tokens: {count} tokens ({tps:.1f} tok/s · {elapsed}s)",
                        approx,
                    )

        def _on_progress(stage: str, completed: int, total: int) -> None:
            if not on_stage:
                return
            elapsed = int(time.perf_counter() - t0)
            ratio = (completed / total) if total else 0.0
            if stage == "nar":
                on_stage(
                    f"[Stage 3/4] Synthesizing acoustic latents: step {completed}/{total} ({elapsed}s)",
                    0.65 + 0.23 * ratio,
                )
            elif stage == "vae":
                on_stage(
                    f"[Stage 4/4] Decoding 48 kHz stereo audio: chunk {completed}/{total} ({elapsed}s)",
                    0.88 + 0.10 * ratio,
                )

        if on_stage:
            on_stage("[Stage 1/4] Moving model to Apple MPS & starting composition...", 0.05)

        song = pipe(
            on_token=_on_token,
            on_progress=_on_progress,
            **kwargs,
        )

        folder_name = output_subdir or f"{slugify(title)}-{song.request_identity[:8]}"
        out_dir = OUTPUTS_DIR / folder_name
        counter = 1
        while out_dir.exists() and any(out_dir.iterdir()):
            out_dir = OUTPUTS_DIR / f"{folder_name}-{counter}"
            counter += 1

        if on_stage:
            on_stage("Saving 48 kHz FLAC audio, ABC score & metadata...", 0.99)
        result_meta = song.save_artifacts(out_dir)
        release_memory()

        return {
            "audio_path": str(out_dir / "audio.flac"),
            "output_dir": str(out_dir),
            "duration_seconds": float(result_meta.get("audio_seconds", len(song.audio) / 48000)),
            "abc": song.abc or "",
            "truncated": song.truncated,
            "timing": song.timing,
            "seed": song.semantic.plan.request.seed,
        }


def convert_audio_on_demand(flac_path: str | Path, target_ext: str) -> Path | None:
    """Convert a generated .flac file to .mp3 or .wav using ffmpeg if needed."""
    src = Path(flac_path)
    if not src.is_file():
        return None
    ext = target_ext.lower().lstrip(".")
    if ext == "flac":
        return src
    dst = src.with_suffix(f".{ext}")
    if dst.is_file():
        return dst
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    cmd = [ffmpeg, "-y", "-i", str(src)]
    if ext == "mp3":
        cmd.extend(["-codec:a", "libmp3lame", "-b:a", "320k"])
    cmd.append(str(dst))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return dst if proc.returncode == 0 and dst.is_file() else None
