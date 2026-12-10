"""Speed and memory optimizations for the lyra (mlx-Yue) MLX backend.

Everything here keeps lyra's arithmetic and RNG call order unchanged, so a
given request + seed still produces the same tokens and latents. The changes
are purely about *scheduling* and *residency*:

1. Pipelined AR decoding (``generate_tokens``): the forward pass for token
   k+1 is queued on the GPU (``mx.async_eval``) before token k is read back to
   Python. The repetition-penalty window lives on-device so building the next
   step never needs the previous token as a Python int. This removes the
   per-token GPU idle gap the stock loop has around ``.item()``.

2. Low-memory acoustic synthesis (``synthesize``): after the conditioning
   prefill of the last chunk, the BF16 AR model is only needed for its final
   RMSNorm. Its transformer layers, embeddings and LM head (~4 GB) are released
   before the 64 flow-matching evaluations, which on 16 GB Macs removes swap
   pressure during the longest stage.

Call ``install()`` once before running the pipeline.
"""
from __future__ import annotations

import gc
import time
from collections.abc import Sequence

import mlx.core as mx
import numpy as np

_INSTALLED = False


# ── 1. Pipelined AR decoding ──────────────────────────────────────────────────
def _native_from_local(local: mx.array, phase: str) -> mx.array:
    """Device-side twin of lyra.sampling.local_to_native."""
    from yue2.protocol import ABC_END, EOD, MUSIC_END

    if phase == "abc":
        return mx.where(local < EOD, local, mx.array(ABC_END, dtype=local.dtype))
    return local + MUSIC_END


def _distribution(logits, sampling, recent_local, step, phase, legacy_off=False):
    """lyra.sampling.distribution with the penalty window as an on-device array.

    Identical arithmetic: ``recent_local`` holds the same phase-local IDs the
    stock version derives from its Python history list.
    """
    from lyra.sampling import _phase_size, end_index

    expected = _phase_size(phase)
    if logits.shape[-1] != expected:
        raise ValueError(f"Expected {expected} projected {phase} logits, got {logits.shape[-1]}")
    scores = logits.astype(logits.dtype if legacy_off else mx.float32)
    end = end_index(phase)
    if step < sampling.min_tokens:
        positions = mx.arange(expected)
        scores = mx.where(positions == end, mx.array(-float("inf"), scores.dtype), scores)

    if sampling.repetition_penalty != 1.0 and recent_local is not None and recent_local.size:
        frequency = mx.zeros((scores.shape[-1],), dtype=scores.dtype)
        frequency = frequency.at[recent_local].add(mx.ones(recent_local.shape, dtype=scores.dtype))
        base = mx.array(sampling.repetition_penalty, dtype=mx.float32)
        alpha = mx.power(base, frequency.astype(mx.float32)).astype(scores.dtype)
        multiplied = (scores * alpha).astype(scores.dtype)
        divided = (scores / alpha).astype(scores.dtype)
        scores = mx.where(scores < 0, multiplied, divided)

    if sampling.temperature == 0:
        return scores
    if sampling.temperature != 1:
        temperature = mx.array(sampling.temperature, dtype=mx.float32)
        scores = (scores.astype(mx.float32) / temperature).astype(scores.dtype)

    k = min(sampling.top_k, expected)
    threshold = mx.min(mx.topk(scores, k, axis=-1), axis=-1, keepdims=True)
    scores = mx.where(scores < threshold, mx.array(-float("inf"), scores.dtype), scores)

    if sampling.top_p < 1:
        indices = mx.argsort(-scores, axis=-1)
        values = mx.take_along_axis(scores, indices, axis=-1)
        probabilities = mx.softmax(values, axis=-1, precise=True)
        preceding_mass = (mx.cumsum(probabilities, axis=-1) - probabilities).astype(scores.dtype)
        removed = preceding_mass.astype(mx.float32) > mx.array(sampling.top_p, dtype=mx.float32)
        minimum = 3 if legacy_off else 1
        removed = removed & (mx.arange(expected) >= minimum)
        values = mx.where(removed, mx.array(-float("inf"), values.dtype), values)
        scores = mx.put_along_axis(values, indices, values, axis=-1)
    return scores


def generate_tokens(
    model,
    prefix: Sequence[int],
    sampling,
    seed: int,
    phase: str,
    negative: Sequence[int] | None = None,
    cfg_scale: float = 1.0,
    legacy_off: bool = False,
    cancelled=None,
    on_token=None,
) -> tuple[list[int], dict, bool]:
    """Drop-in replacement for lyra.ar.generate_tokens with a pipelined loop."""
    from lyra import ar as lar
    from lyra.sampling import RequestRNG, end_index, guided_logits, local_to_native
    from yue2.protocol import CONTEXT

    if phase not in {"abc", "semantic"}:
        raise ValueError("phase must be 'abc' or 'semantic'")
    prefix = lar._native_tokens(prefix, model.args.vocab_size)
    if len(prefix) + sampling.max_tokens > CONTEXT:
        raise ValueError("Prefix + requested generation budget exceeds 24576; no implicit truncation")
    if cfg_scale != 1.0 and negative is None:
        raise ValueError("CFG requires a negative prefix")
    negative_tokens = None
    if negative is not None:
        negative_tokens = lar._native_tokens(negative, model.args.vocab_size)
        if len(negative_tokens) + sampling.max_tokens > CONTEXT:
            raise ValueError("Negative prefix + generation budget exceeds context")
    if cancelled is not None and cancelled():
        raise InterruptedError("Cancelled before prefill")

    rng = RequestRNG(seed)
    window = max(int(sampling.penalty_window), 0)
    positive_cache = negative_cache = None
    mx.synchronize()
    started = time.perf_counter()
    try:
        conditional, positive_cache = lar.prefill(
            model, prefix, capacity=len(prefix) + sampling.max_tokens,
            phase=phase, cancelled=cancelled,
        )
        unconditional = None
        if cfg_scale != 1.0:
            unconditional, negative_cache = lar.prefill(
                model, negative_tokens, capacity=len(negative_tokens) + sampling.max_tokens,
                phase=phase, cancelled=cancelled,
            )
        mx.eval(conditional) if unconditional is None else mx.eval(conditional, unconditional)
        mx.synchronize()
        prefill_seconds = time.perf_counter() - started

        def sample(cond, uncond, recent, step):
            logits = guided_logits(cond, uncond, cfg_scale)
            scores = _distribution(logits, sampling, recent, step, phase, legacy_off)
            if sampling.temperature == 0:
                return mx.argmax(scores, axis=-1)
            return rng.categorical(scores)

        def advance(local_token: mx.array):
            input_id = _native_from_local(local_token, phase).reshape(1, 1).astype(mx.int32)
            hidden = model.model(input_id, cache=positive_cache)
            cond = lar.project_logits(model, hidden[:, -1, :], phase)
            uncond = None
            if negative_cache is not None:
                negative_hidden = model.model(input_id, cache=negative_cache)
                uncond = lar.project_logits(model, negative_hidden[:, -1, :], phase)
            return cond, uncond

        history: list[int] = []
        first = None
        eos = False
        end = end_index(phase)
        recent = mx.zeros((0,), dtype=mx.int32)

        current = sample(conditional, unconditional, recent, 0)
        mx.async_eval(current)
        for step in range(sampling.max_tokens):
            if cancelled is not None and cancelled():
                raise InterruptedError(f"Cancelled during {phase}")
            following = None
            if step + 1 < sampling.max_tokens:
                # Queue token step+1 before reading token step back to Python.
                flat = current.reshape(-1).astype(mx.int32)
                recent = mx.concatenate([recent, flat])[-window:] if window else recent
                cond, uncond = advance(current)
                following = sample(cond, uncond, recent, step + 1)
                mx.async_eval(following)

            local_token = int(current.item())
            token = local_to_native(local_token, phase)
            if first is None:
                first = time.perf_counter() - started
            if on_token is not None:
                on_token(phase, token)
            if local_token == end:
                eos = True
                break
            history.append(token)
            current = following

        mx.synchronize()
        seconds = time.perf_counter() - started
        count = len(history) + int(eos)
        timing = {
            "seconds": seconds,
            "prefill_seconds": prefill_seconds,
            "ttft_seconds": first,
            "output_tokens": count,
            "content_tokens": len(history),
            "output_tps": count / seconds,
            "prefix_tokens": len(prefix),
            "cfg_branches": 1 if cfg_scale == 1.0 else 2,
            "execution": "pipelined",
            "attention": "sdpa",
            "backend": "mlx",
        }
        return history, timing, not eos
    finally:
        lar._close_caches(positive_cache)
        lar._close_caches(negative_cache)


# ── 2. Low-memory acoustic synthesis ──────────────────────────────────────────
def _release_conditioning_weights(model) -> None:
    """Keep only the final RMSNorm of the shared BF16 AR model."""
    ar = model.ar_model
    ar.model.layers = []
    ar.model.embed_tokens = None
    ar.lm_head = None
    gc.collect()
    mx.synchronize()
    mx.clear_cache()


def synthesize(
    model,
    prefix,
    codec,
    seed,
    *,
    steps=32,
    context=None,
    cancelled=None,
    on_progress=None,
    noise=None,
    query_chunk_size=None,
) -> np.ndarray:
    """lyra.nar.synthesize, releasing BF16 AR weights before the final ODE solve.

    After this returns the shared BF16 AR model is unusable; the caller must
    drop it (``pipe._bf16_ar = pipe._nar = None``) so lyra reloads it next time.
    """
    from lyra import nar as lnar
    from yue2.protocol import CONTEXT

    context = CONTEXT if context is None else context
    steps = lnar._positive_integer(steps, "steps")
    if noise is None:
        from lyra.pipeline import initial_noise

        noise = initial_noise(len(codec), seed)
    chunks = lnar._chunks_with_supplied_noise(prefix, codec, seed, context, noise)
    expected_frames = sum(len(chunk.noise) for chunk in chunks)
    total_steps = steps * len(chunks)
    output: list[np.ndarray] = []
    for index, chunk in enumerate(chunks):
        if cancelled is not None and cancelled():
            raise InterruptedError("Cancelled before acoustic prefill")
        engine = lnar.CachedNAR(model, chunk, query_chunk_size=query_chunk_size, cancelled=cancelled)
        try:
            if index == len(chunks) - 1:
                _release_conditioning_weights(model)
            progress = None
            if on_progress is not None:
                def progress(completed, _total, *, _index=index):
                    on_progress(_index * steps + completed, total_steps)
            output.append(engine.solve(steps, cancelled, progress))
        finally:
            engine.close()
            mx.clear_cache()

    result = output[0] if len(output) == 1 else np.concatenate(output, axis=0)
    if result.shape != (expected_frames, lnar._LATENT_DIM) or not np.isfinite(result).all():
        raise RuntimeError("Acoustic synthesis returned invalid latents")
    return result


def install() -> None:
    """Route lyra's pipeline through the optimized functions (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    from lyra import ar as lar
    from lyra import nar as lnar

    lar.generate_tokens = generate_tokens
    lnar.synthesize = synthesize
    _INSTALLED = True
