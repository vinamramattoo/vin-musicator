"""Unified YuE2 inference engine supporting Apple Silicon MLX and PyTorch backends."""
from __future__ import annotations

import dataclasses
import gc
import importlib.util
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from .config import (
    HF_CACHE_DIR,
    MLX_YUE2_MODEL_DIR,
    OUTPUTS_DIR,
    YUE2_MODEL_DIR,
    YUE2_VAE_DIR,
    ensure_dirs,
)
from .library import slugify
from .setup import PROFILES, get_active_profile


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _clean_apple_double(directory: Path) -> None:
    """Remove macOS exFAT AppleDouble (._*) files that break safetensors/hash checks."""
    if not directory.is_dir():
        return
    for p in directory.rglob("._*"):
        try:
            p.unlink()
        except OSError:
            pass


def models_present() -> dict[str, bool]:
    """Check whether local MLX or PyTorch model weights exist."""
    mlx_vae = MLX_YUE2_MODEL_DIR.parent / "mlx-Yue2-Vae" / "config.json"
    return {
        "mlx_yue2": (MLX_YUE2_MODEL_DIR / "conversion.json").is_file()
        and (mlx_vae.is_file() or (YUE2_VAE_DIR / "config.json").is_file()),
        "yue2_3b": (YUE2_MODEL_DIR / "config.json").is_file()
        and (YUE2_MODEL_DIR / "qwen.tiktoken").is_file(),
        "yue2_vae": (YUE2_VAE_DIR / "config.json").is_file(),
    }


def available_precisions() -> list[str]:
    """AR precisions whose converted weight files are actually on disk (MLX)."""
    files = {"8bit": "ar-8bit.safetensors", "bf16": "ar-bf16.safetensors", "4bit": "ar-4bit.safetensors"}
    return [p for p, f in files.items() if (MLX_YUE2_MODEL_DIR / f).is_file()] or ["8bit"]


QUALITY_PRESETS = {
    # label: (ode_steps, description)
    "Studio": (32, "Full 32-step acoustic solve - best detail, slowest"),
    "Balanced": (16, "16 steps - about 2x faster audio synthesis"),
    "Fast draft": (8, "8 steps - about 4x faster, for quick ideas"),
}


def quality_label(ode_steps: int | None) -> str:
    for label, (steps, _desc) in QUALITY_PRESETS.items():
        if steps == ode_steps:
            return label
    return f"{ode_steps} steps"


STUDIO_STEPS = QUALITY_PRESETS["Studio"][0]


def song_ode_steps(song: dict) -> int:
    """Acoustic solver steps a song's current audio was rendered with."""
    if isinstance(song.get("ode_steps"), int):
        return song["ode_steps"]
    out = Path(song.get("output_dir", ""))
    for name, path in (("render", out / "render.json"), ("config", out / "config.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        steps = data.get("ode_steps") if name == "render" else data.get("generation", {}).get("ode_steps")
        if isinstance(steps, int):
            return steps
    return STUDIO_STEPS


def _song_timing(out: Path) -> dict:
    for name in ("render.json", "result.json"):
        try:
            timing = json.loads((out / name).read_text(encoding="utf-8")).get("timing") or {}
        except (OSError, ValueError):
            continue
        if timing.get("nar_seconds"):
            return timing
    return {}


def estimate_render_seconds(song: dict, ode_steps: int = STUDIO_STEPS) -> float:
    """Rough wall-clock estimate for re-rendering a song's audio at ``ode_steps``.

    Uses the song's own measured synthesis speed when available, otherwise a
    model fitted on an M4 MacBook Air (16.5 s per evaluation at 5,700 frames,
    attention makes cost grow ~1.3x with length).
    """
    out = Path(song.get("output_dir", ""))
    timing = _song_timing(out)
    old_steps = timing.get("ode_steps") or song_ode_steps(song)
    if timing.get("nar_seconds") and old_steps:
        per_step = timing["nar_seconds"] / old_steps
        vae = timing.get("vae_seconds", 30.0)
    else:
        frames = max(float(song.get("duration_seconds", 180.0)) * 25.0, 1.0)
        per_step = 33.0 * (frames / 5702.0) ** 1.3
        vae = 30.0 * frames / 5702.0
    return per_step * ode_steps + vae + 30.0


def active_backend() -> str:
    profile = get_active_profile()
    preferred = PROFILES[profile]["backend"]
    if preferred == "mlx" and _has_pkg("lyra") and _has_pkg("mlx"):
        return "mlx"
    if _has_pkg("torch") and _has_pkg("yue2"):
        return "torch"
    return preferred


def get_system_info() -> dict[str, Any]:
    """Return hardware, backend, and model readiness info."""
    profile = get_active_profile()
    backend = active_backend()
    info: dict[str, Any] = {
        "profile": profile,
        "profile_label": PROFILES[profile]["label"],
        "backend": backend,
        "models": models_present(),
        "hf_cache_dir": str(HF_CACHE_DIR),
    }
    if backend == "mlx" and _has_pkg("mlx"):
        import mlx.core as mx

        info["mlx_version"] = getattr(mx, "__version__", "installed")
        info["device"] = "mlx-gpu"
        info["model_dir"] = str(MLX_YUE2_MODEL_DIR)
        info["ready"] = info["models"]["mlx_yue2"]
    elif _has_pkg("torch"):
        import torch

        mps = bool(torch.backends.mps.is_available())
        cuda = bool(torch.cuda.is_available())
        info["torch_version"] = torch.__version__
        info["device"] = "cuda" if cuda else ("mps" if mps else "cpu")
        info["model_dir"] = str(YUE2_MODEL_DIR)
        info["ready"] = info["models"]["yue2_3b"] and info["models"]["yue2_vae"]
    else:
        info["device"] = "unconfigured"
        info["ready"] = False
    return info


def release_memory() -> None:
    """Trigger garbage collection and clear accelerator cache."""
    gc.collect()
    if _has_pkg("mlx"):
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass
    if _has_pkg("torch"):
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class StudioEngine:
    """Manages a single cached YuE2Pipeline (MLX or PyTorch)."""

    def __init__(self) -> None:
        self._pipe = None
        self._pipe_key: tuple[Any, ...] | None = None

    def get_pipeline(
        self,
        *,
        device: str = "auto",
        low_vram: bool = False,
        memory_budget_gib: float = 12.0,
        precision: str = "8bit",
        ode_steps: int = 32,
    ):
        backend = active_backend()
        if backend == "mlx" and precision not in available_precisions():
            precision = available_precisions()[0]
        key = (backend, device, low_vram, float(memory_budget_gib), precision)
        if self._pipe is not None and self._pipe_key == key:
            self._set_ode_steps(ode_steps)
            return self._pipe

        self.unload()
        status = models_present()

        if backend == "mlx":
            if not status["mlx_yue2"]:
                raise FileNotFoundError(
                    "MLX weights not found in models/mlx-Yue2-3B. Run Setup in System page."
                )
            _clean_apple_double(MLX_YUE2_MODEL_DIR)
            vae_dir = MLX_YUE2_MODEL_DIR.parent / "mlx-Yue2-Vae"
            if not (vae_dir / "config.json").is_file():
                vae_dir = YUE2_VAE_DIR
            _clean_apple_double(vae_dir)

            from lyra import GenerationConfig, YuE2Pipeline
            import lyra.measure as _lyra_measure

            from . import mlx_fast

            mlx_fast.install()

            if not getattr(_lyra_measure.GPUExecution, "_vm_16gb_patched", False):
                def _lenient_check_sample(self_guard, sample):
                    if self_guard._baseline is None:
                        self_guard._baseline = sample
                    footprint = sample["physical_footprint_bytes"]
                    if footprint > self_guard.memory_budget_gib * _lyra_measure._GIB:
                        raise MemoryError(
                            f"Process footprint {footprint / _lyra_measure._GIB:.2f} GiB exceeds "
                            f"{self_guard.memory_budget_gib:g} GiB budget"
                        )
                    pressure = sample["system_memory_pressure_level"]
                    if pressure >= 4:
                        raise MemoryError(f"Critical system memory pressure (level={pressure})")

                _lyra_measure.GPUExecution._check_sample = _lenient_check_sample
                _lyra_measure.GPUExecution._vm_16gb_patched = True

            self._pipe = YuE2Pipeline.from_pretrained(
                str(MLX_YUE2_MODEL_DIR),
                vae=str(vae_dir),
                local_files_only=True,
                precision=precision,
                generation_config=GenerationConfig(ode_steps=int(ode_steps)),
                memory_budget_gib=memory_budget_gib,
                progress=False,
            )
            self._pipe_key = key
            return self._pipe

        if not (status["yue2_3b"] and status["yue2_vae"]):
            raise FileNotFoundError(
                "PyTorch models not found in models/YuE2-3B and models/YuE2-Vae."
            )
        _clean_apple_double(YUE2_MODEL_DIR)
        _clean_apple_double(YUE2_VAE_DIR)

        from yue2 import GenerationConfig, YuE2Pipeline

        self._pipe = YuE2Pipeline.from_pretrained(
            str(YUE2_MODEL_DIR),
            vae=str(YUE2_VAE_DIR),
            local_files_only=True,
            cache_dir=str(HF_CACHE_DIR),
            device=device,
            offload_ar=bool(low_vram),
            memory_budget_gib=memory_budget_gib,
            generation_config=GenerationConfig(ode_steps=int(ode_steps)),
            progress=False,
        )
        self._pipe_key = key
        return self._pipe

    def _set_ode_steps(self, ode_steps: int) -> None:
        """Change the acoustic solver step count without reloading any weights."""
        cfg = self._pipe.generation_config
        if cfg.ode_steps != int(ode_steps):
            self._pipe.generation_config = dataclasses.replace(cfg, ode_steps=int(ode_steps))

    def unload(self) -> None:
        if self._pipe is not None:
            try:
                self._pipe.close()
            except Exception:
                pass
            self._pipe = None
            self._pipe_key = None
        release_memory()

    def render_song(
        self,
        output_dir: str | Path,
        *,
        ode_steps: int = STUDIO_STEPS,
        precision: str = "8bit",
        device: str = "auto",
        low_vram: bool = False,
        memory_budget_gib: float = 12.0,
        on_stage: Callable[[str, float], None] | None = None,
    ) -> dict[str, Any]:
        """Re-synthesize a saved song's audio at a new quality, reusing its composition.

        The ABC score, semantic tokens, seed and noise are read from the song's
        artifact folder, so melody, vocals and arrangement are unchanged; only
        the acoustic flow-matching step count differs. The previous audio is
        kept once as ``audio-draft.flac`` for comparison.
        """
        return _render_song_impl(
            self, output_dir, ode_steps=ode_steps, precision=precision, device=device,
            low_vram=low_vram, memory_budget_gib=memory_budget_gib, on_stage=on_stage,
        )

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
        low_vram: bool = False,
        precision: str = "8bit",
        ode_steps: int = 32,
        memory_budget_gib: float = 12.0,
        on_stage: Callable[[str, float], None] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if on_stage:
            msg = "Loading model into memory..." if self._pipe is None else "Preparing planner..."
            on_stage(msg, 0.05)

        pipe = self.get_pipeline(
            device=device,
            low_vram=low_vram,
            memory_budget_gib=memory_budget_gib,
            precision=precision,
            ode_steps=ode_steps,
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
                approx = min(0.95, 0.12 + 0.83 * (state["count"] / 600.0))
                on_stage(
                    f"Planning ABC score: {state['count']} tokens ({tps:.1f} tok/s · {elapsed}s)",
                    approx,
                )

        if on_stage:
            on_stage("Starting ABC score planner...", 0.10)

        try:
            plan = pipe.plan(on_token=_on_token, **kwargs)
        except BaseException:
            self.unload()
            raise
        release_memory()
        if on_stage:
            on_stage("ABC score ready.", 1.0)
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
        low_vram: bool = False,
        precision: str = "8bit",
        ode_steps: int = 32,
        memory_budget_gib: float = 12.0,
        output_subdir: str | None = None,
        on_stage: Callable[[str, float], None] | None = None,
    ) -> dict[str, Any]:
        ensure_dirs()
        backend = active_backend()
        t0 = time.perf_counter()
        if on_stage:
            msg = "Loading model into memory..." if self._pipe is None else "Preparing pipeline..."
            on_stage(msg, 0.02)

        pipe = self.get_pipeline(
            device=device,
            low_vram=low_vram,
            memory_budget_gib=memory_budget_gib,
            precision=precision,
            ode_steps=ode_steps,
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

            if phase == "semantic" and _tok == 151852 and backend == "mlx":
                if on_stage:
                    elapsed = int(now - t0)
                    on_stage(
                        f"[Stage 3/4] Synthesizing acoustics & decoding 48 kHz audio ({elapsed}s)...",
                        0.72,
                    )
                return

            if on_stage and (count == 1 or count % 15 == 0):
                dt = max(now - (token_state["phase_t0"] or now), 0.01)
                tps = count / dt
                elapsed = int(now - t0)
                if phase == "abc":
                    approx = min(0.20, 0.05 + 0.15 * (count / 600.0))
                    on_stage(
                        f"[Stage 1/4] Planning ABC score: {count} tokens ({tps:.1f} tok/s · {elapsed}s)",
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
                now = time.perf_counter()
                nar_t0 = token_state.setdefault("nar_t0", now)
                eta = ""
                if completed and now > nar_t0:
                    remaining = (now - nar_t0) / completed * (total - completed)
                    eta = f" · ~{int(remaining // 60)}m {int(remaining % 60):02d}s left"
                on_stage(
                    f"[Stage 3/4] Synthesizing acoustics: step {completed}/{total}{eta} ({elapsed}s)",
                    0.65 + 0.23 * ratio,
                )
            elif stage == "vae":
                on_stage(
                    f"[Stage 4/4] Decoding 48 kHz audio: chunk {completed}/{total} ({elapsed}s)",
                    0.88 + 0.10 * ratio,
                )

        if on_stage:
            on_stage("[Stage 1/4] Starting composition...", 0.05)

        try:
            if backend == "mlx":
                import mlx.core as mx
                from lyra.pipeline import SongResult, initial_noise
                from yue2.storage import identity

                from . import mlx_fast

                def _on_progress_nar(completed: int, total: int) -> None:
                    _on_progress("nar", completed, total)

                req_kwargs = {}
                if seed is not None:
                    req_kwargs["seed"] = int(seed)
                if cfg_scale is not None:
                    req_kwargs["cfg_scale"] = float(cfg_scale)
                request = pipe._request(
                    style,
                    lyrics,
                    cot=cot,
                    abc=(abc if abc and abc.strip() else None),
                    **req_kwargs,
                )
                sem_sampling = kwargs.get("semantic_sampling")
                config = pipe.effective_config(request, None, sem_sampling)
                request_id = identity({"request": request.to_dict(), "config": config, "weights": pipe.weights})
                t_start = time.perf_counter()

                plan = pipe.plan(request=request, on_token=_on_token)
                semantic = pipe.generate_semantic(plan, sampling=sem_sampling, on_token=_on_token)

                # Free AR model before loading BF16 conditioning + NAR (~2.66 GB saved)
                pipe._ar = None
                mx.synchronize()
                mx.clear_cache()

                if on_stage:
                    on_stage(f"[Stage 3/4] Loading acoustic model ({int(time.perf_counter() - t0)}s)...", 0.66)
                noise = initial_noise(len(semantic.tokens), request.seed)
                nar_start = time.perf_counter()
                nar_model = pipe._load_model(for_nar=True)
                if on_stage:
                    on_stage(f"[Stage 3/4] Preparing acoustic conditioning ({int(time.perf_counter() - t0)}s)...", 0.67)
                token_state["nar_t0"] = time.perf_counter()
                latents = mlx_fast.synthesize(
                    nar_model,
                    semantic.plan.prefix,
                    semantic.tokens,
                    request.seed,
                    steps=pipe.generation_config.ode_steps,
                    context=pipe.generation_config.context,
                    cancelled=pipe._guarded_cancelled(None),
                    on_progress=_on_progress_nar,
                    noise=noise,
                    query_chunk_size=pipe.query_chunk_size,
                )
                del nar_model
                nar_seconds = time.perf_counter() - nar_start

                # mlx_fast.synthesize gutted the shared BF16 AR (only its final norm
                # survived), so drop both references; lyra reloads them next song.
                pipe._nar = None
                pipe._bf16_ar = None
                mx.synchronize()
                mx.clear_cache()

                if on_stage:
                    on_stage(f"[Stage 4/4] Decoding 48 kHz stereo audio ({int(time.perf_counter() - t0)}s)...", 0.88)
                vae_start = time.perf_counter()
                audio = pipe.decode(latents)
                timing = {
                    "ode_steps": pipe.generation_config.ode_steps,
                    "abc": plan.timing,
                    "semantic": semantic.timing,
                    "nar_seconds": nar_seconds,
                    "vae_seconds": time.perf_counter() - vae_start,
                    "load": dict(pipe.load_timing),
                    "e2e_seconds": time.perf_counter() - t_start,
                }
                song = SongResult(audio, 48000, semantic, latents, config, pipe.weights, timing, request_id, noise)
            else:
                song = pipe(on_token=_on_token, on_progress=_on_progress, **kwargs)
        except BaseException:
            self.unload()
            raise

        folder_name = output_subdir or f"{slugify(title)}-{song.request_identity[:8]}"
        out_dir = OUTPUTS_DIR / folder_name
        counter = 1
        while out_dir.exists() and any(out_dir.iterdir()):
            out_dir = OUTPUTS_DIR / f"{folder_name}-{counter}"
            counter += 1

        if on_stage:
            on_stage("Saving FLAC audio & score...", 0.99)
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


def _render_song_impl(engine: "StudioEngine", output_dir, *, ode_steps, precision, device, low_vram,
                      memory_budget_gib, on_stage) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    out = Path(output_dir)
    request = json.loads((out / "request.json").read_text(encoding="utf-8"))
    plan_data = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    tokens = [int(t) for t in np.load(out / "semantic.npy").tolist()]
    prefix = [int(t) for t in plan_data["prefix"]]
    seed = int(request["seed"])
    previous_steps = song_ode_steps({"output_dir": str(out)})
    backend = active_backend()
    t0 = time.perf_counter()

    def stage(msg: str, frac: float) -> None:
        if on_stage:
            on_stage(msg, frac)

    stage("Loading the acoustic model…", 0.03)
    pipe = engine.get_pipeline(
        device=device, low_vram=low_vram, memory_budget_gib=memory_budget_gib,
        precision=precision, ode_steps=ode_steps,
    )
    nar_t0 = {"t": None}

    def on_progress(completed: int, total: int) -> None:
        now = time.perf_counter()
        eta = ""
        if completed and nar_t0["t"]:
            remaining = (now - nar_t0["t"]) / completed * (total - completed)
            eta = f" · about {int(remaining // 60)}m {int(remaining % 60):02d}s left"
        stage(f"Adding detail: step {completed} of {total}{eta}", 0.08 + 0.82 * completed / max(total, 1))

    try:
        if backend == "mlx":
            import mlx.core as mx
            from lyra.pipeline import initial_noise

            from . import mlx_fast

            noise_file = out / "noise.npy"
            noise = np.load(noise_file) if noise_file.is_file() else initial_noise(len(tokens), seed)
            if noise.shape != (len(tokens), 64):
                noise = initial_noise(len(tokens), seed)
            pipe._ar = None
            mx.synchronize()
            mx.clear_cache()
            nar_model = pipe._load_model(for_nar=True)
            stage("Preparing the song's conditioning…", 0.07)
            nar_t0["t"] = time.perf_counter()
            nar_start = time.perf_counter()
            latents = mlx_fast.synthesize(
                nar_model, prefix, tokens, seed,
                steps=ode_steps, context=pipe.generation_config.context,
                cancelled=pipe._guarded_cancelled(None), on_progress=on_progress,
                noise=noise, query_chunk_size=pipe.query_chunk_size,
            )
            del nar_model
            pipe._nar = None
            pipe._bf16_ar = None
            mx.synchronize()
            mx.clear_cache()
        else:
            from yue2.pipeline import SemanticResult, SymbolicPlan

            req = pipe._request(
                request["style"], request["lyrics"], cot=request.get("cot", "full"),
                abc=request.get("abc"), seed=seed, cfg_scale=float(request.get("cfg_scale", 1.0)),
            )
            plan = SymbolicPlan(req, plan_data.get("abc"), list(plan_data.get("abc_ids") or []), prefix)
            stage(f"Adding detail with {ode_steps} steps…", 0.10)
            nar_start = time.perf_counter()
            latents = pipe.synthesize(SemanticResult(plan, tokens, {}, False))
        nar_seconds = time.perf_counter() - nar_start

        stage("Decoding 48 kHz stereo audio…", 0.92)
        vae_start = time.perf_counter()
        audio = np.clip(pipe.decode(latents), -1, 1).astype(np.float32)
        vae_seconds = time.perf_counter() - vae_start
    except BaseException:
        engine.unload()
        raise

    stage("Saving the new version…", 0.98)
    audio_file = out / "audio.flac"
    draft_audio = out / "audio-draft.flac"
    if not draft_audio.exists() and audio_file.exists():
        shutil.copy2(audio_file, draft_audio)
        draft_latent = out / "latent.npy"
        if draft_latent.exists():
            shutil.copy2(draft_latent, out / "latent-draft.npy")
    tmp = out / "audio.rendering.flac"
    sf.write(tmp, audio, 48000, subtype="PCM_24")
    os.replace(tmp, audio_file)
    np.save(out / "latent.npy", np.asarray(latents, dtype=np.float32))
    for ext in ("mp3", "wav"):
        stale = out / f"audio.{ext}"
        if stale.exists():
            stale.unlink()
    timing = {
        "ode_steps": int(ode_steps),
        "nar_seconds": nar_seconds,
        "vae_seconds": vae_seconds,
        "e2e_seconds": time.perf_counter() - t0,
    }
    (out / "render.json").write_text(
        json.dumps(
            {"ode_steps": int(ode_steps), "previous_ode_steps": previous_steps,
             "draft_audio": draft_audio.name if draft_audio.exists() else None,
             "rendered_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "timing": timing},
            indent=2,
        ),
        encoding="utf-8",
    )
    release_memory()
    stage("Done", 1.0)
    return {"audio_path": str(audio_file), "ode_steps": int(ode_steps), "timing": timing}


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
