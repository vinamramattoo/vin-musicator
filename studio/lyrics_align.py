"""Line-by-line lyric timing for a finished song.

The song's lyrics are already known, so this does not need a perfect
transcript: a small Whisper model (MLX, 4-bit, ~460 MB) listens to the song
and gives rough word timestamps, then those words are matched against the
written lyrics in order. Matched words anchor each line's start and end;
lines the model did not hear are filled in between their neighbours.

The result is saved next to the song as ``lyrics_timing.json``:
``{"version", "model", "ok", "coverage", "lines": [{"line", "start", "end"}], "heard": [...]}``
where ``line`` is the index into ``song["lyrics"].splitlines()``.
"""
from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from math import gcd
from pathlib import Path
from typing import Any, Callable

from . import config  # noqa: F401  (sets HF cache paths inside the project)

MODEL_REPO = "mlx-community/whisper-large-v3-turbo-q4"
TIMING_FILE = "lyrics_timing.json"
VERSION = 1

# A line counts as "heard" when at least one of its words matched. If too few
# words matched, the timing is saved but not used (ok = False).
MIN_COVERAGE = 0.2
MIN_TIMED_LINES = 3
LINE_TAIL_SECONDS = 0.6      # keep a line lit a little after its last word
WORD_SECONDS = 0.35          # rough length of a sung word, for filling gaps

_TAG_RE = re.compile(r"\[[^\]]*\]")
_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)


# ── Lyrics ───────────────────────────────────────────────────────────────────

def _norm(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower().replace("’", "'").replace("‘", "'")
    return _WORD_RE.findall(text)


def sung_lines(lyrics: str) -> list[tuple[int, list[str]]]:
    """(line index, words) for each line that is meant to be sung.

    Skips blank lines, section tags like ``[Chorus]`` or ``[Verse 1 - soft]``,
    and lines fully wrapped in parentheses, which are usually notes such as
    ``(Insert Verse 1)`` rather than sung words.
    """
    out = []
    for i, raw in enumerate(lyrics.splitlines()):
        s = _TAG_RE.sub(" ", raw).strip()
        if not s or (s.startswith("(") and s.endswith(")")):
            continue
        words = _norm(s)
        if words:
            out.append((i, words))
    return out


def _prompt_from(lines: list[tuple[int, list[str]]], limit: int = 600) -> str:
    text = ""
    for _, words in lines:
        if len(text) > limit:
            break
        text += " ".join(words) + ", "
    return text.strip(" ,")


def _language_hint(lyrics: str) -> str | None:
    letters = [c for c in lyrics if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) > 0.95:
        return "en"
    return None  # let Whisper detect it


# ── Listening ────────────────────────────────────────────────────────────────

def _load_audio_16k(path: str):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        g = gcd(int(sr), 16000)
        audio = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
    return audio


def transcribe_words(audio_path: str, prompt: str, language: str | None) -> list[tuple[str, float, float]]:
    """(word, start, end) for every word Whisper hears, in order."""
    import mlx_whisper

    result = mlx_whisper.transcribe(
        _load_audio_16k(audio_path),
        path_or_hf_repo=MODEL_REPO,
        verbose=None,
        language=language,
        word_timestamps=True,
        initial_prompt=prompt or None,
        condition_on_previous_text=False,
        temperature=(0.0, 0.2, 0.4),
        hallucination_silence_threshold=2.0,
    )
    words = []
    for seg in result.get("segments", []):
        for w in seg.get("words", []) or []:
            for token in _norm(w.get("word", "")):
                words.append((token, float(w["start"]), float(w["end"])))
    return words


def unload_model() -> None:
    try:
        import mlx.core as mx
        from mlx_whisper.transcribe import ModelHolder

        ModelHolder.model = None
        ModelHolder.model_path = None
        mx.clear_cache()
    except Exception:
        pass


# ── Matching ─────────────────────────────────────────────────────────────────

def _similar(a: str, b: str, cache: dict) -> float:
    if a == b:
        return 1.0
    key = (a, b)
    if key not in cache:
        if abs(len(a) - len(b)) > 3:
            cache[key] = 0.0
        else:
            cache[key] = SequenceMatcher(None, a, b, autojunk=False).ratio()
    return cache[key]


def align_words(lyric: list[str], heard: list[str]) -> list[int]:
    """For each lyric word, the index of the heard word it matches, or -1.

    Global alignment that keeps both sequences in order. Skipping a lyric word
    (not sung, or misheard) or a heard word (extra repeats, ad-libs, noise) has
    a small cost, so the matcher prefers real matches but never forces them.
    """
    n, m = len(lyric), len(heard)
    if not n or not m:
        return [-1] * n
    GAP = -0.4
    cache: dict = {}
    prev = [j * GAP for j in range(m + 1)]
    back = bytearray((n + 1) * (m + 1))  # 0 diag, 1 skip lyric, 2 skip heard
    for j in range(1, m + 1):
        back[j] = 2
    for i in range(1, n + 1):
        cur = [i * GAP] + [0.0] * m
        back[i * (m + 1)] = 1
        a = lyric[i - 1]
        row = i * (m + 1)
        for j in range(1, m + 1):
            s = _similar(a, heard[j - 1], cache)
            match = 2.0 * s if s >= 0.75 else -1.0
            d, u, l = prev[j - 1] + match, prev[j] + GAP, cur[j - 1] + GAP
            if d >= u and d >= l:
                cur[j], back[row + j] = d, 0
            elif u >= l:
                cur[j], back[row + j] = u, 1
            else:
                cur[j], back[row + j] = l, 2
        prev = cur
    out = [-1] * n
    i, j = n, m
    while i > 0 and j > 0:
        step = back[i * (m + 1) + j]
        if step == 0:
            if _similar(lyric[i - 1], heard[j - 1], cache) >= 0.75:
                out[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return out


def line_timing(lines: list[tuple[int, list[str]]], heard: list[tuple[str, float, float]],
                duration: float) -> dict[str, Any]:
    flat = [w for _, words in lines for w in words]
    match = align_words(flat, [w for w, _, _ in heard])

    timed: list[dict[str, Any]] = []
    k = 0
    for idx, words in lines:
        hits = [(p, match[k + p]) for p in range(len(words)) if match[k + p] >= 0]
        k += len(words)
        if hits:
            first_pos, first = hits[0]
            last_pos, last = hits[-1]
            start = heard[first][1] - first_pos * WORD_SECONDS
            end = heard[last][2] + (len(words) - 1 - last_pos) * WORD_SECONDS
            timed.append({"line": idx, "start": start, "end": end, "heard": True})
        else:
            timed.append({"line": idx, "start": None, "end": None, "heard": False, "n": len(words)})

    matched_words = sum(1 for x in match if x >= 0)
    coverage = matched_words / len(flat) if flat else 0.0

    # Keep heard lines in order and not overlapping.
    last_start = 0.0
    for t in timed:
        if t["heard"]:
            t["start"] = max(t["start"], last_start)
            t["end"] = max(t["end"], t["start"] + 0.3)
            last_start = t["start"]

    # Fill lines that weren't heard, between the heard lines around them.
    anchors = [i for i, t in enumerate(timed) if t["heard"]]
    for a, b in zip(anchors, anchors[1:]):
        gap = timed[a + 1:b]
        if not gap:
            continue
        lo, hi = timed[a]["end"], timed[b]["start"]
        total = sum(t["n"] for t in gap)
        pos = lo
        for t in gap:
            span = (hi - lo) * t["n"] / total if total else 0.0
            t["start"], t["end"] = pos, pos + span
            pos += span

    out_lines = []
    for i, t in enumerate(timed):
        if t["start"] is None:
            continue  # before the first or after the last heard line
        nxt = next((u["start"] for u in timed[i + 1:] if u["start"] is not None), duration)
        end = min(t["end"] + LINE_TAIL_SECONDS, nxt) if t["heard"] else nxt
        out_lines.append({"line": t["line"], "start": round(t["start"], 2), "end": round(max(end, t["start"]), 2)})

    ok = coverage >= MIN_COVERAGE and sum(1 for t in timed if t["heard"]) >= MIN_TIMED_LINES
    return {"ok": ok, "coverage": round(coverage, 3), "lines": out_lines}


# ── Entry points ─────────────────────────────────────────────────────────────

def timing_path(song: dict[str, Any]) -> Path:
    return Path(song["output_dir"]) / TIMING_FILE


def load_timing(song: dict[str, Any]) -> dict[str, Any] | None:
    try:
        data = json.loads(timing_path(song).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return data if data.get("version") == VERSION else None


def available() -> bool:
    """True when the lyric timing model can run here (Apple Silicon with mlx-whisper)."""
    from importlib.util import find_spec

    return find_spec("mlx_whisper") is not None


def can_sync(song: dict[str, Any]) -> bool:
    return bool(song.get("output_dir") and sung_lines(song.get("lyrics") or "") and available())


def sync_song(song: dict[str, Any], on_stage: Callable[[str, float], None] | None = None) -> dict[str, Any]:
    """Times the song's lyrics and saves ``lyrics_timing.json`` next to its audio."""
    lines = sung_lines(song.get("lyrics") or "")
    if not lines:
        raise ValueError("This song has no lyrics to sync.")
    if on_stage:
        on_stage("Listening to the vocals", 0.1)
    heard = transcribe_words(song["audio_path"], _prompt_from(lines), _language_hint(song["lyrics"]))
    if on_stage:
        on_stage("Matching lyrics", 0.9)
    result = line_timing(lines, heard, float(song.get("duration_seconds") or 0) or (heard[-1][2] if heard else 0.0))
    data = {"version": VERSION, "model": MODEL_REPO, **result, "heard": [[w, round(s, 2), round(e, 2)] for w, s, e in heard]}
    path = timing_path(song)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return data
