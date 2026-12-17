"""Vin-Musicator — Local AI music, playlist, and album studio."""
from __future__ import annotations

import hashlib
import html
import json
import os
import random
import re
import time
from datetime import datetime
from pathlib import Path

# Keep all caches inside the project folder before importing MLX/PyTorch.
import studio.config  # noqa: F401
from studio import jobs as jobq
import streamlit as st
import streamlit.components.v1 as components
from streamlit import runtime

from studio.config import HF_CACHE_DIR, OUTPUTS_DIR, PROJECT_DIR
from studio.engine import (
    QUALITY_PRESETS,
    STUDIO_STEPS,
    StudioEngine,
    available_precisions,
    build_collection_zip,
    convert_audio_on_demand,
    estimate_render_seconds,
    export_playlists_mp3,
    get_system_info,
    quality_label,
    song_ode_steps,
)
import importlib
import studio.library as _studio_library

if not hasattr(_studio_library, "rename_song"):
    importlib.reload(_studio_library)

from studio.library import (
    add_song_to_playlist,
    append_song_to_album,
    create_album,
    create_playlist,
    delete_album,
    delete_playlist,
    delete_song,
    get_song,
    list_albums,
    list_playlists,
    list_songs,
    load_draft_state,
    remove_song_from_album,
    remove_song_from_playlist,
    rename_song,
    save_draft_state,
    toggle_favorite,
)
from studio.lyrics_align import can_sync, load_timing
from studio.setup import PROFILES, apply_profile, detect_recommended_profile, get_active_profile

st.set_page_config(page_title="Vin-Musicator", page_icon="🎵", layout="wide")

ACCENT = "#f25b73"
ACCENT_GRAD = "linear-gradient(135deg, #ff8a5c 0%, #f25b73 45%, #c445d6 100%)"

BASE_CSS = """
<style>
  html, body, .stApp {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif;
  }
  .block-container { padding-top: 2.2rem; padding-bottom: 130px; max-width: 1240px; }
  [data-testid="stHeader"] { background: transparent; }
  [data-testid="stSidebarContent"] { padding-bottom: 96px; }
  section[data-testid="stSidebar"] { border-right: 1px solid rgba(255,255,255,0.06); }
  .stElementContainer:has(iframe[height="0"]) { display: none; }
  h1, h2, h3 { letter-spacing: -0.02em; }

  /* ── Brand + sidebar nav ─────────────────────────────── */
  .vm-brand { display: flex; align-items: center; gap: 10px; margin: 0 0 18px 2px; }
  .vm-brand-mark {
    width: 34px; height: 34px; border-radius: 10px; background: ACCENT_GRAD;
    display: flex; align-items: center; justify-content: center; font-size: 17px;
    box-shadow: 0 6px 18px rgba(242,91,115,0.35);
  }
  .vm-brand-name { font-weight: 700; font-size: 17px; letter-spacing: -0.01em; }
  .vm-brand-sub { font-size: 11.5px; color: #8b8b96; margin-top: 1px; }
  [class*="st-key-nav-"] button {
    justify-content: flex-start !important; border: none !important; background: transparent !important;
    color: #a1a1aa !important; padding: 0.55rem 0.8rem !important; font-weight: 500 !important;
    min-height: 40px;
  }
  [class*="st-key-nav-"] button > div, [class*="st-key-coll-"] button > div { justify-content: flex-start !important; width: 100%; gap: 10px; }
  [class*="st-key-nav-"] button:hover { background: rgba(255,255,255,0.05) !important; color: #fff !important; }
  [class*="st-key-nav-on-"] button { background: rgba(255,255,255,0.08) !important; color: #fff !important; }
  [class*="st-key-nav-on-"] button [data-testid="stIconMaterial"] { color: ACCENT; }
  .vm-side-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: #6b6b76; margin: 18px 0 6px 4px; }
  .vm-side-stats { font-size: 12px; color: #8b8b96; line-height: 1.7; padding-left: 4px; }
  .vm-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 6px; vertical-align: middle; }

  /* ── Page header ─────────────────────────────────────── */
  .vm-page-head h1 { font-size: 2.1rem; font-weight: 750; margin: 0; padding: 0; }
  .vm-page-head p { color: #8b8b96; margin: 4px 0 18px 0; font-size: 0.95rem; }
  .vm-section { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; color: #8b8b96; font-weight: 600; margin: 6px 0 8px 2px; }

  /* ── Buttons ─────────────────────────────────────────── */
  [data-testid="stBaseButton-primary"] {
    background: ACCENT_GRAD !important; border: none !important; color: #fff !important; font-weight: 600 !important;
    box-shadow: 0 6px 20px rgba(242,91,115,0.25);
  }
  [data-testid="stBaseButton-primary"]:hover { filter: brightness(1.08); }
  [data-testid="stBaseButton-primary"]:disabled { filter: grayscale(0.6) brightness(0.7); box-shadow: none; }
  .st-key-generate button { min-height: 54px; font-size: 1.05rem !important; border-radius: 14px !important; }

  /* ── Covers ──────────────────────────────────────────── */
  .vm-cover {
    position: relative; border-radius: 12px; overflow: hidden; aspect-ratio: 1 / 1; width: 100%;
    display: flex; align-items: flex-end; justify-content: flex-start;
    box-shadow: 0 18px 40px rgba(0,0,0,0.45);
  }
  .vm-cover::after {
    content: ""; position: absolute; inset: 0;
    background: radial-gradient(circle at 75% 20%, rgba(255,255,255,0.22), transparent 45%),
                radial-gradient(circle at 15% 90%, rgba(0,0,0,0.35), transparent 50%);
  }
  .vm-cover span {
    position: relative; z-index: 1; font-weight: 800; color: rgba(255,255,255,0.92);
    padding: 0 0 6% 8%; font-size: 3.4rem; letter-spacing: -0.04em; text-shadow: 0 2px 14px rgba(0,0,0,0.3);
  }

  /* ── Song rows ───────────────────────────────────────── */
  [class*="st-key-row-"] { padding: 6px 10px 6px 8px; border-radius: 12px; transition: background 0.15s ease; }
  [class*="st-key-row-"]:hover { background: rgba(255,255,255,0.045); }
  [class*="st-key-row-"] [data-testid="stHorizontalBlock"] { flex-wrap: nowrap !important; gap: 10px !important; }
  [class*="st-key-row-"] [data-testid="stColumn"] { flex: 0 0 40px !important; min-width: 40px !important; width: 40px !important; }
  [class*="st-key-row-"] [data-testid="stColumn"]:has([class*="st-key-vmplay-"]) { flex-basis: 54px !important; min-width: 54px !important; width: 54px !important; }
  [class*="st-key-row-"] [data-testid="stColumn"]:has(.vm-idx) { flex-basis: 26px !important; min-width: 26px !important; width: 26px !important; }
  [class*="st-key-row-"] [data-testid="stColumn"]:has(.vm-dur) { flex-basis: 46px !important; min-width: 46px !important; width: 46px !important; }
  [class*="st-key-row-"] [data-testid="stColumn"]:has(.vm-title) { flex: 1 1 auto !important; min-width: 0 !important; width: auto !important; }
  [class*="st-key-vmplay-"] button {
    width: 52px !important; height: 52px; min-height: 52px; padding: 0 !important; border: none !important;
    border-radius: 9px !important; color: transparent !important; box-shadow: 0 4px 12px rgba(0,0,0,0.35);
  }
  [class*="st-key-vmplay-"] button * { color: inherit !important; font-size: 26px !important; }
  [class*="st-key-vmplay-"] button:hover { color: #fff !important; box-shadow: inset 0 0 0 100px rgba(0,0,0,0.38); }
  .vm-title { font-weight: 600; font-size: 0.97rem; color: #f4f4f5; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; line-height: 1.3; }
  .vm-chips { margin-top: 5px; display: flex; flex-wrap: wrap; gap: 5px; max-height: 24px; overflow: hidden; }
  .vm-chips.vm-wrap { max-height: none; }
  .vm-chip {
    font-size: 11.5px; color: #c4c4cc; background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.06);
    padding: 1px 8px; border-radius: 999px; white-space: nowrap;
  }
  .vm-dur { color: #8b8b96; font-size: 0.85rem; font-variant-numeric: tabular-nums; text-align: right; }
  .vm-idx { color: #6b6b76; font-size: 0.9rem; text-align: center; font-variant-numeric: tabular-nums; }
  [class*="st-key-fav-"] button, [class*="st-key-rm-"] button, [class*="st-key-more-"] button {
    border: none !important; background: transparent !important; color: #8b8b96 !important; min-height: 36px;
  }
  [class*="st-key-fav-"] button:hover, [class*="st-key-rm-"] button:hover, [class*="st-key-more-"] button:hover {
    color: #fff !important; background: rgba(255,255,255,0.06) !important;
  }
  [class*="st-key-fav-on-"] button { color: ACCENT !important; }
  [class*="st-key-more-"] [data-testid="stPopoverButton"] svg { display: none; }

  /* ── Cards & hero ────────────────────────────────────── */
  .vm-kicker { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em; color: ACCENT; font-weight: 700; }
  .vm-hero-title { font-size: 2.3rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1; margin: 6px 0 6px 0; }
  .vm-hero-meta { color: #a1a1aa; font-size: 0.92rem; margin-bottom: 12px; }
  .vm-lyrics {
    white-space: pre-wrap; line-height: 1.8; font-size: 1.18rem; font-weight: 600; color: #ffffff;
    background: rgba(255,255,255,0.025); border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px; padding: 1.3rem 1.5rem; max-height: 560px; overflow-y: auto; position: relative;
  }
  .vm-lyrics .vm-ly { transition: color 0.25s ease, text-shadow 0.25s ease; }
  .vm-lyrics.vm-live { color: rgba(255,255,255,0.45); }
  .vm-lyrics.vm-live .vm-ly.vm-on { color: #ffffff; text-shadow: 0 0 18px rgba(255,255,255,0.35); }
  .st-key-np-sync { display: none !important; }
  .vm-lyrics .vm-tag { color: ACCENT; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; }
  .vm-empty {
    border: 1px dashed rgba(255,255,255,0.12); border-radius: 14px; padding: 2.2rem 1.5rem; text-align: center; color: #8b8b96;
  }
  .vm-empty b { color: #e4e4e7; display: block; font-size: 1.05rem; margin-bottom: 4px; }
  [class*="st-key-coll-"] button { justify-content: flex-start !important; min-height: 46px; }
  [class*="st-key-coll-off-"] button { background: transparent !important; border-color: rgba(255,255,255,0.07) !important; }
  .vm-badge {
    display: inline-block; margin-left: 8px; vertical-align: 2px; font-size: 10.5px; font-weight: 700;
    letter-spacing: 0.04em; text-transform: uppercase; padding: 1px 7px; border-radius: 999px;
    color: #fbbf24; background: rgba(251,191,36,0.12); border: 1px solid rgba(251,191,36,0.28);
  }
  .vm-badge.busy { color: #fda4af; background: rgba(242,91,115,0.12); border-color: rgba(242,91,115,0.35); }
  .vm-badge.studio { color: #a7f3d0; background: rgba(52,211,153,0.10); border-color: rgba(52,211,153,0.28); }
  .vm-qnum { color: #71717a; font-weight: 700; font-size: 0.95rem; text-align: center; }
  .vm-qmeta { color: #a1a1aa; font-size: 0.82rem; margin-top: 2px; }
  .vm-qstatus { font-size: 0.78rem; font-weight: 700; letter-spacing: 0.03em; }
  .vm-qstatus.done { color: #34d399; } .vm-qstatus.failed { color: #f87171; } .vm-qstatus.cancelled { color: #71717a; }
  .vm-side-job { font-weight: 600; font-size: 0.9rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .st-key-side-queue, .st-key-create-queue { background: rgba(242,91,115,0.04); }
  .st-key-q-running { border: 1px solid rgba(242,91,115,0.35) !important; background: rgba(242,91,115,0.05); }
  .vm-stat { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.07); border-radius: 14px; padding: 14px 16px; }
  .vm-stat-label { font-size: 0.75rem; color: #8b8b96; text-transform: uppercase; letter-spacing: 0.08em; }
  .vm-stat-value { font-size: 1.3rem; font-weight: 700; margin-top: 4px; }
</style>
""".replace("ACCENT_GRAD", ACCENT_GRAD).replace("ACCENT", ACCENT)

st.markdown(BASE_CSS, unsafe_allow_html=True)

STYLE_SUGGESTIONS = [
    "pop", "indie", "lo-fi", "cinematic", "R&B", "rock", "acoustic", "electronic", "synthwave",
    "jazz", "hip hop", "ballad", "dreamy", "upbeat", "melancholic", "female vocals", "male vocals", "piano",
]


@st.cache_resource
def get_engine() -> StudioEngine:
    return StudioEngine()


@st.cache_resource
def ensure_api_server() -> tuple[str, int] | None:
    if os.environ.get("VIN_API_DISABLE") == "1":
        return None
    from studio.api import start_api_server

    return start_api_server()


ensure_api_server()


def _media_url(song: dict) -> str:
    """Register audio file with Streamlit's built-in media_file_mgr (same-origin /media/...)."""
    path = song.get("audio_path", "")
    if not path or not Path(path).is_file():
        return ""
    if runtime.exists():
        return runtime.get_instance().media_file_mgr.add(path, "audio/flac", f"vm_{song['id']}")
    return ""


PERSISTED_KEYS = (
    "nav",
    "now_playing_id",
    "create_title",
    "create_style",
    "create_lyrics",
    "create_instrumental",
    "create_cot",
    "create_abc",
    "create_random_seed",
    "create_seed",
    "create_cfg",
    "create_max_tokens",
    "create_low_vram",
    "create_device",
    "create_precision",
    "create_ode_steps",
)


def _init_state() -> None:
    defaults = {
        "nav": "Create",
        "now_playing_id": None,
        "play_nonce": 0,
        "play_order": None,
        "create_title": "City Lights",
        "create_style": "English, warm piano pop, expressive female voice, acoustic piano, bass and drums, 88 BPM",
        "create_lyrics": "[Verse]\nNeon fades along the lane\nFootsteps keep the time of rain\n\n[Chorus]\nLet the day come into view\nEvery road begins with you",
        "create_instrumental": False,
        "create_cot": "full",
        "create_abc": "",
        "create_random_seed": True,
        "create_seed": 831001,
        "create_cfg": 1.0,
        "create_max_tokens": 0,
        "create_low_vram": False,
        "create_device": "auto",
        "create_precision": "8bit",
        "create_ode_steps": 8,
        "last_generated": None,
    }
    saved = load_draft_state()
    for k, v in saved.items():
        if k in defaults and v is not None:
            defaults[k] = v
    if saved.get("last_generated_id") and st.session_state.get("last_generated") is None:
        found = get_song(saved["last_generated_id"])
        if found:
            defaults["last_generated"] = found

    # Streamlit drops a widget's value when its page isn't shown, so the form is
    # also kept in memory (``_form_mem``) and restored from there first.
    form_mem = st.session_state.setdefault("_form_mem", {})
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = form_mem.get(k, v)
    for k in PERSISTED_KEYS:
        if k in st.session_state:
            st.session_state[k] = st.session_state[k]
            form_mem[k] = st.session_state[k]
    if "_last_saved_snapshot" not in st.session_state:
        st.session_state["_last_saved_snapshot"] = {k: st.session_state.get(k) for k in PERSISTED_KEYS}

    if "pending_create_abc" in st.session_state:
        st.session_state["create_abc"] = st.session_state.pop("pending_create_abc")


def _save_form_now() -> None:
    """Saves the form immediately (used by widget callbacks, which always run)."""
    _persist_draft_state()


def _persist_draft_state() -> None:
    """Saves only the fields this browser tab changed, so another open tab can't overwrite them."""
    form_mem = st.session_state.setdefault("_form_mem", {})
    for k in PERSISTED_KEYS:
        if k in st.session_state and st.session_state[k] is not None:
            form_mem[k] = st.session_state[k]
    last = st.session_state.setdefault("_last_saved_snapshot", {})
    changed = {k: v for k, v in form_mem.items() if last.get(k) != v}
    last_song = st.session_state.get("last_generated")
    if isinstance(last_song, dict) and last_song.get("id") and last.get("last_generated_id") != last_song["id"]:
        changed["last_generated_id"] = last_song["id"]
    if changed:
        snapshot = load_draft_state()
        snapshot.update(changed)
        save_draft_state(snapshot)
        last.update(changed)


def _trigger_play(song_id: str, order: list[str] | None = None) -> None:
    st.session_state["now_playing_id"] = song_id
    st.session_state["play_nonce"] = int(time.time() * 1000)
    if order:
        st.session_state["play_order"] = list(order)


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds or 0)))
    return f"{sec // 60}:{sec % 60:02d}"


def _fmt_total(seconds: float) -> str:
    sec = max(0, int(round(seconds or 0)))
    if sec >= 3600:
        return f"{sec // 3600} hr {(sec % 3600) // 60} min"
    return f"{sec // 60} min {sec % 60} sec"


def _fmt_date(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%b %d, %Y")
    except (TypeError, ValueError):
        return ""


def _fmt_when(iso: str) -> str:
    """'9:42 PM' today, otherwise 'Dec 9, 9:42 PM'."""
    try:
        when = datetime.fromisoformat(iso)
    except (TypeError, ValueError):
        return ""
    clock = when.strftime("%I:%M %p").lstrip("0")
    return clock if when.date() == datetime.now().date() else f"{when.strftime('%b %d')}, {clock}"


def _read_abc(song: dict) -> str:
    abc_file = Path(song.get("output_dir", "")) / "score.abc"
    return abc_file.read_text(encoding="utf-8") if abc_file.is_file() else ""


# ── Visual helpers ────────────────────────────────────────────────────────────
def _cover_bg(seed: str) -> str:
    """Deterministic gradient 'cover art' for a song / album id."""
    h = int(hashlib.md5(seed.encode()).hexdigest()[:8], 16)
    h1 = h % 360
    h2 = (h1 + 35 + (h >> 9) % 90) % 360
    ang = (h >> 17) % 360
    return f"linear-gradient({ang}deg, hsl({h1} 80% 60%), hsl({h2} 70% 30%))"


def _cover_html(seed: str, title: str, font_rem: float = 3.4) -> str:
    initial = html.escape((title.strip()[:1] or "♪").upper())
    return (
        f"<div class='vm-cover' style='background:{_cover_bg(seed)}'>"
        f"<span style='font-size:{font_rem}rem'>{initial}</span></div>"
    )


def _style_tags(style: str, limit: int = 4) -> list[str]:
    tags = [t.strip() for t in (style or "").replace("\n", ",").split(",") if t.strip()]
    return [t if len(t) <= 30 else t[:28] + "…" for t in tags[:limit]]


def _chips_html(style: str, limit: int = 4, wrap: bool = False) -> str:
    return f"<div class='vm-chips{' vm-wrap' if wrap else ''}'>" + "".join(
        f"<span class='vm-chip'>{html.escape(t)}</span>" for t in _style_tags(style, limit)
    ) + "</div>"


def _lyrics_html(lyrics: str, timing: dict | None = None, song_id: str = "") -> str:
    """Lyrics block; with usable timing each sung line carries its start/end so
    the player can light up the line being sung."""
    times = {t["line"]: t for t in timing["lines"]} if timing and timing.get("ok") else {}
    out = []
    for i, line in enumerate(lyrics.splitlines()):
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            out.append(f"<span class='vm-tag'>{html.escape(s[1:-1])}</span>")
        elif i in times:
            t = times[i]
            out.append(f"<span class='vm-ly' data-s='{t['start']}' data-e='{t['end']}'>{html.escape(line)}</span>")
        else:
            out.append(html.escape(line))
    cls, attrs = ("vm-lyrics vm-timed", f" data-song='{html.escape(song_id)}'") if times else ("vm-lyrics", "")
    return f"<div class='{cls}'{attrs}>" + "\n".join(out) + "</div>"


def _page_header(title: str, subtitle: str = "") -> None:
    sub = f"<p>{html.escape(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f"<div class='vm-page-head'><h1>{html.escape(title)}</h1>{sub}</div>",
        unsafe_allow_html=True,
    )


def _section(label: str) -> None:
    st.markdown(f"<div class='vm-section'>{html.escape(label)}</div>", unsafe_allow_html=True)


def _empty(title: str, body: str) -> None:
    st.markdown(f"<div class='vm-empty'><b>{html.escape(title)}</b>{html.escape(body)}</div>", unsafe_allow_html=True)


def _fmt_eta(seconds: float) -> str:
    minutes = max(1, int(round(seconds / 60)))
    return f"about {minutes} min" if minutes < 60 else f"about {minutes // 60} h {minutes % 60} min"


def _is_draft(song: dict) -> bool:
    return song_ode_steps(song) < STUDIO_STEPS


def _quality_badge(song: dict, *, show_studio: bool = False) -> str:
    queued = UPGRADE_STATE.get(song.get("id"))
    if queued:
        return f"<span class='vm-badge busy'>{'Upgrading' if queued in jobq.ACTIVE else 'Upgrade queued'}</span>"
    if _is_draft(song):
        return "<span class='vm-badge'>Draft</span>"
    if show_studio:
        return "<span class='vm-badge studio'>Studio</span>"
    return ""


def _flash(message: str, icon: str = ":material/check_circle:") -> None:
    st.session_state.setdefault("flash", []).append((message, icon))


def _queued_message(title: str, position: int) -> str:
    if position <= 1:
        return f"Creating “{title}”"
    return f"“{title}” queued · #{position}"


def _request_upgrade(song_id: str) -> None:
    song = song_by_id.get(song_id)
    if not song or song_id in jobq.active_upgrade_ids():
        return
    _, position = jobq.enqueue(
        "upgrade",
        title=song["title"],
        style=song.get("style", ""),
        song_id=song_id,
        params={
            "ode_steps": STUDIO_STEPS,
            "precision": st.session_state.get("create_precision", "8bit"),
            "device": st.session_state.get("create_device", "auto"),
            "low_vram": bool(st.session_state.get("create_low_vram", False)),
        },
        estimate_seconds=estimate_render_seconds(song, STUDIO_STEPS),
    )
    msg = f"Upgrading “{song['title']}”" if position <= 1 else _queued_message(song["title"], position)
    _flash(msg, ":material/queue_music:")


def _upgrade_button(song: dict, key: str, *, primary: bool = True, full_width: bool = True) -> None:
    state = UPGRADE_STATE.get(song["id"])
    if state:
        st.button(
            "Upgrading…" if state in jobq.ACTIVE else "Upgrade queued",
            key=key,
            icon=":material/hourglass_top:",
            disabled=True,
            use_container_width=full_width,
        )
        return
    st.button(
        f"Upgrade to Studio · {_fmt_eta(estimate_render_seconds(song, STUDIO_STEPS)).replace('about ', '~')}",
        key=key,
        type="primary" if primary else "secondary",
        icon=":material/high_quality:",
        on_click=_request_upgrade,
        args=(song["id"],),
        use_container_width=full_width,
    )


def _cover_tile_css(songs: list[dict]) -> str:
    rules = [f'[class*="st-key-vmplay-{s["id"]}-"] button {{ background: {_cover_bg(s["id"])} !important; }}' for s in songs]
    return "<style>" + "\n".join(rules) + "</style>"


# ── Song actions ──────────────────────────────────────────────────────────────
def _render_downloads(song: dict, key_prefix: str) -> None:
    audio_path = Path(song["audio_path"])
    if not audio_path.is_file():
        st.warning("Audio file missing.")
        return
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "FLAC",
        data=lambda p=audio_path: p.read_bytes(),
        file_name=f"{song['title']}.flac",
        mime="audio/flac",
        key=f"{key_prefix}_flac",
        on_click="ignore",
        icon=":material/download:",
        use_container_width=True,
    )
    for col, ext, mime in ((c2, "mp3", "audio/mpeg"), (c3, "wav", "audio/wav")):
        target = audio_path.with_suffix(f".{ext}")
        if target.is_file():
            col.download_button(
                ext.upper(),
                data=lambda p=target: p.read_bytes(),
                file_name=f"{song['title']}.{ext}",
                mime=mime,
                key=f"{key_prefix}_dl_{ext}",
                on_click="ignore",
                icon=":material/download:",
                use_container_width=True,
            )
        elif col.button(f"{ext.upper()}", key=f"{key_prefix}_mk_{ext}", icon=":material/sync:", help=f"Convert to {ext.upper()}", use_container_width=True):
            with st.spinner(f"Converting to {ext.upper()}…"):
                convert_audio_on_demand(audio_path, ext)
            st.rerun()


def _render_rename_song(song: dict, key_prefix: str) -> None:
    r1, r2 = st.columns([3, 1.5], vertical_alignment="bottom")
    new_title = r1.text_input("Song name", value=song.get("title", ""), key=f"{key_prefix}_rename_input")
    if r2.button("Save", key=f"{key_prefix}_rename_save", icon=":material/edit:", use_container_width=True):
        cleaned = new_title.strip()
        if cleaned and cleaned != song.get("title", ""):
            rename_song(song["id"], cleaned)
            _flash(f"Renamed to “{cleaned}”", ":material/edit:")
            st.rerun()


def _render_collection_picker(song: dict, key_prefix: str, albums: list[dict], playlists: list[dict]) -> None:
    if albums:
        alb_map = {a["title"]: a["id"] for a in albums}
        a1, a2 = st.columns([3, 1.5], vertical_alignment="bottom")
        sel_alb = a1.selectbox("Album", list(alb_map.keys()), key=f"{key_prefix}_alb_sel")
        if a2.button("Add", key=f"{key_prefix}_alb_add", icon=":material/add:", use_container_width=True):
            append_song_to_album(alb_map[sel_alb], song["id"])
            st.toast(f"Added to '{sel_alb}'", icon=":material/album:")
    else:
        a1, a2 = st.columns([3, 1.5], vertical_alignment="bottom")
        new_alb = a1.text_input("Album", placeholder="New album name…", key=f"{key_prefix}_new_alb")
        if a2.button("Create", key=f"{key_prefix}_mk_alb", icon=":material/add:", use_container_width=True) and new_alb.strip():
            alb = create_album(title=new_alb, artist="Vin-Musicator", genre="")
            append_song_to_album(alb["id"], song["id"])
            st.toast(f"Created '{new_alb}' & added song", icon=":material/album:")
            st.rerun()

    if playlists:
        pl_map = {p["name"]: p["id"] for p in playlists}
        p1, p2 = st.columns([3, 1.5], vertical_alignment="bottom")
        sel_pl = p1.selectbox("Playlist", list(pl_map.keys()), key=f"{key_prefix}_pl_sel")
        if p2.button("Add", key=f"{key_prefix}_pl_add", icon=":material/add:", use_container_width=True):
            add_song_to_playlist(pl_map[sel_pl], song["id"])
            st.toast(f"Added to '{sel_pl}'", icon=":material/queue_music:")
    else:
        p1, p2 = st.columns([3, 1.5], vertical_alignment="bottom")
        new_pl = p1.text_input("Playlist", placeholder="New playlist name…", key=f"{key_prefix}_new_pl")
        if p2.button("Create", key=f"{key_prefix}_mk_pl", icon=":material/add:", use_container_width=True) and new_pl.strip():
            pl = create_playlist(new_pl)
            add_song_to_playlist(pl["id"], song["id"])
            st.toast(f"Created '{new_pl}' & added song", icon=":material/queue_music:")
            st.rerun()


def _remix(song: dict) -> None:
    st.session_state["create_title"] = f"{song['title']} (Remix)"
    st.session_state["create_style"] = song.get("style", "")
    st.session_state["create_lyrics"] = song.get("lyrics", "")
    st.session_state["create_cot"] = "melody"
    st.session_state["create_abc"] = _read_abc(song)
    st.session_state["nav"] = "Create"


def _song_menu(song: dict, ctx: str) -> None:
    """Contents of the ⋯ popover on a song row."""
    sid = song["id"]
    st.markdown(f"**{html.escape(song['title'])}**")
    st.caption(
        f"{_fmt_duration(song.get('duration_seconds', 0))} · {quality_label(song_ode_steps(song))} · "
        f"seed {song.get('seed', '–')} · {_fmt_date(song.get('created_at', ''))}"
    )
    if _is_draft(song):
        _upgrade_button(song, f"{ctx}_upg_{sid}")
    _section("Rename")
    _render_rename_song(song, f"{ctx}_{sid}")
    _section("Add to")
    _render_collection_picker(song, f"{ctx}_{sid}", albums, playlists)
    _section("Download")
    _render_downloads(song, f"{ctx}_{sid}")
    st.divider()
    a1, a2 = st.columns(2)
    if a1.button("Remix", key=f"{ctx}_remix_{sid}", icon=":material/auto_awesome:", use_container_width=True):
        _remix(song)
        st.rerun()
    if a2.button("Delete", key=f"{ctx}_del_{sid}", icon=":material/delete:", use_container_width=True):
        delete_song(sid)
        if st.session_state.get("now_playing_id") == sid:
            st.session_state["now_playing_id"] = None
        st.rerun()


def _song_row(
    song: dict,
    ctx: str,
    order: list[str],
    *,
    index: int | None = None,
    removable: bool = False,
    menu: bool = True,
    chips: int = 4,
) -> bool:
    """Render one song row. Returns True if the remove (✕) button was clicked."""
    sid = song["id"]
    removed = False
    with st.container(key=f"row-{sid}-{ctx}"):
        widths: list[float] = [0.4] if index is not None else []
        widths += [0.75, 6.0, 0.7, 0.45]
        if menu:
            widths.append(0.45)
        if removable:
            widths.append(0.45)
        cols = list(st.columns(widths, vertical_alignment="center", gap="small"))
        if index is not None:
            cols.pop(0).markdown(f"<div class='vm-idx'>{index}</div>", unsafe_allow_html=True)
        c_cover, c_info, c_dur, c_fav = cols[:4]
        rest = cols[4:]

        if c_cover.button(":material/play_arrow:", key=f"vmplay-{sid}-{ctx}"):
            _trigger_play(sid, order)
        c_info.markdown(
            f"<div class='vm-title'>{html.escape(song['title'])}{_quality_badge(song)}</div>"
            + _chips_html(song.get("style", ""), chips),
            unsafe_allow_html=True,
        )
        c_dur.markdown(f"<div class='vm-dur'>{_fmt_duration(song.get('duration_seconds', 0))}</div>", unsafe_allow_html=True)
        fav = bool(song.get("favorite"))
        if c_fav.button(
            ":material/favorite:" if fav else ":material/favorite_border:",
            key=f"fav-{'on' if fav else 'off'}-{sid}-{ctx}",
            help="Unfavorite" if fav else "Favorite",
        ):
            toggle_favorite(sid)
            st.rerun()
        if menu:
            with rest.pop(0).container(key=f"more-{sid}-{ctx}"):
                with st.popover(":material/more_horiz:", use_container_width=True):
                    _song_menu(song, ctx)
        if removable:
            with rest.pop(0):
                removed = st.button(":material/close:", key=f"rm-{sid}-{ctx}", help="Remove from list")
    return removed


# ── Bottom player ─────────────────────────────────────────────────────────────
_PLAYER_VERSION = 13
_PLAYER_JS_PATH = Path(__file__).parent / "studio" / "player.js"


def _player_src() -> str:
    """Player JS as a JS string literal, safe to embed inside a <script> tag."""
    js = _PLAYER_JS_PATH.read_text().replace("PLAYER_VERSION", str(_PLAYER_VERSION))
    return json.dumps(js).replace("</", "<\\/")


def _mount_bottom_player(songs: list[dict]) -> None:
    """Inject a persistent bottom player bar into window.parent.document."""
    queue = []
    for s in songs:
        url = _media_url(s)
        if url:
            queue.append(
                {
                    "id": s["id"],
                    "title": s["title"],
                    "style": ", ".join(_style_tags(s.get("style", ""), 3)),
                    "duration": _fmt_duration(s.get("duration_seconds", 0)),
                    "cover": _cover_bg(s["id"]),
                    "url": url,
                }
            )
    payload = json.dumps(
        {
            "queue": queue,
            "order": st.session_state.get("play_order") or [q["id"] for q in queue],
            "requestedId": st.session_state.get("now_playing_id"),
            "playNonce": st.session_state.get("play_nonce", 0),
        }
    )

    player_src = _player_src()
    components.html(
        f"""
<script>
(function() {{
  const data = {payload};
  const win = window.parent;
  const doc = win.document;
  if (!win.__vmPlayer || win.__vmPlayer.version !== {_PLAYER_VERSION}) {{
    const s = doc.createElement('script');
    s.textContent = {player_src};
    doc.head.appendChild(s);
  }}
  win.__vmPlayer.update(data);
}})();
</script>
""",
        height=0,
    )


_init_state()


def _sync_now_playing() -> None:
    sid = (st.session_state.get("np_sync") or "").split("|")[0]
    if sid and get_song(sid):
        st.session_state["now_playing_id"] = sid  # no new play request: the bar is already playing it


with st.container(key="np-sync"):
    st.text_input("vm-np-sync", key="np_sync", label_visibility="collapsed", on_change=_sync_now_playing)

engine = get_engine()
songs = sorted(list_songs(), key=lambda s: s.get("created_at", ""), reverse=True)
albums = list_albums()
playlists = list_playlists()
song_by_id = {s["id"]: s for s in songs}
all_ids = [s["id"] for s in songs]
sys_info = get_system_info()
models_ok = bool(sys_info.get("ready"))
is_mlx = sys_info.get("backend") == "mlx"

jobq.ensure_worker()  # resumes a queue left waiting, and clears tasks from a crashed worker
queue_jobs = jobq.list_jobs()
UPGRADE_STATE = {
    j["song_id"]: j["status"]
    for j in queue_jobs
    if j.get("kind") == "upgrade" and j.get("song_id") and j.get("status") in ("queued",) + jobq.ACTIVE
}
LYRICS_STATE = jobq.active_song_jobs("lyrics", queue_jobs)
QUEUE_BUSY = any(j.get("status") in ("queued",) + jobq.ACTIVE for j in queue_jobs)
if "seen_finished" not in st.session_state:
    st.session_state["seen_finished"] = {j["id"] for j in queue_jobs if j.get("status") in jobq.FINISHED}

st.markdown(_cover_tile_css(songs), unsafe_allow_html=True)

# ── Background queue (live views) ───────────────────────────────────────────
def _live(fn):
    """Runs ``fn`` as a fragment that refreshes every 2 s while the queue has work."""
    return st.fragment(run_every=2 if QUEUE_BUSY else None)(fn)


def _poll_jobs() -> list[dict]:
    if QUEUE_BUSY:
        jobq.ensure_worker()  # notices a crashed worker while the page is open
    return jobq.list_jobs()


def _watch_completions(jobs_now: list[dict]) -> None:
    """Announces finished tasks and refreshes the whole app so new songs appear."""
    finished = {j["id"]: j for j in jobs_now if j.get("status") in jobq.FINISHED}
    seen = st.session_state.get("seen_finished", set())
    new = [finished[i] for i in finished if i not in seen]
    still_busy = any(j.get("status") in ("queued",) + jobq.ACTIVE for j in jobs_now)
    if not new and still_busy == QUEUE_BUSY:
        return
    st.session_state["seen_finished"] = set(finished)
    for job in new:
        if job["status"] == "done" and job["kind"] == "lyrics":
            _flash(f"Lyrics synced · “{job['title']}”", ":material/lyrics:")
        elif job["status"] == "done" and job["kind"] == "upgrade":
            _flash(f"“{job['title']}” upgraded to Studio", ":material/high_quality:")
        elif job["status"] == "done":
            _flash(f"“{job['title']}” is ready", ":material/music_note:")
        elif job["status"] == "failed":
            _flash(f"“{job['title']}” failed: {job.get('error', 'unknown error')}", ":material/error:")
    st.rerun(scope="app")


def _job_kind_label(job: dict) -> str:
    if job.get("kind") == "upgrade":
        return "Upgrade"
    if job.get("kind") == "lyrics":
        return "Lyrics sync"
    return quality_label(int(job.get("params", {}).get("ode_steps", STUDIO_STEPS)))


def _job_cover_seed(job: dict) -> str:
    return job.get("result_song_id") or job.get("song_id") or job["id"]


def _short_message(msg: str) -> str:
    msg = re.sub(r"\s*\(\d+s\)\.*$", "", msg or "")
    return re.sub(r"^\[Stage (\d)/4\]\s*", r"\1/4 · ", msg)


def _go_to(page: str) -> None:
    _save_form_now()
    st.session_state["nav"] = page


def _open_queue() -> None:
    st.session_state["nav"] = "Queue"


def _split_jobs(jobs_now: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    active = [j for j in jobs_now if j.get("status") in jobq.ACTIVE]
    waiting = [j for j in jobs_now if j.get("status") == "queued"]
    finished = [j for j in reversed(jobs_now) if j.get("status") in jobq.FINISHED]
    return active, waiting, finished


def _sidebar_queue_status() -> None:
    jobs_now = _poll_jobs()
    _watch_completions(jobs_now)
    active, waiting, _ = _split_jobs(jobs_now)
    if not active and not waiting:
        return
    with st.container(border=True, key="side-queue"):
        if active:
            job = active[0]
            st.markdown(
                f"<div class='vm-kicker'>{ {'upgrade': 'Upgrading', 'lyrics': 'Syncing lyrics'}.get(job['kind'], 'Creating') }</div>"
                f"<div class='vm-side-job'>{html.escape(job['title'])}</div>",
                unsafe_allow_html=True,
            )
            with st.container(key=f"side-prog-{job['id']}"):
                st.progress(float(job.get("progress", 0.0)), text=_short_message(job.get("message", "")))
        if waiting:
            st.caption(f"{len(waiting)} waiting")
        if st.button("Open queue", key="side_open_queue", icon=":material/queue_music:", use_container_width=True):
            _open_queue()
            st.rerun(scope="app")


def _create_queue_panel() -> None:
    """The Create page's "In progress" list: what's being made and what's next."""
    jobs_now = _poll_jobs()
    _watch_completions(jobs_now)
    active, waiting, _ = _split_jobs(jobs_now)
    if not active and not waiting:
        return
    st.write("")
    _section("In progress")
    with st.container(border=True, key="create-queue"):
        for job in (active + waiting)[:4]:
            c1, c2 = st.columns([0.55, 4], vertical_alignment="center")
            c1.markdown(_cover_html(_job_cover_seed(job), job["title"], 1.1), unsafe_allow_html=True)
            with c2:
                if job["status"] in jobq.ACTIVE:
                    st.markdown(f"<div class='vm-title'>{html.escape(job['title'])}</div>", unsafe_allow_html=True)
                    with st.container(key=f"cq-prog-{job['id']}"):
                        st.progress(float(job.get("progress", 0.0)), text=_short_message(job.get("message", "")))
                else:
                    pos = waiting.index(job) + 1
                    st.markdown(
                        f"<div class='vm-title'>{html.escape(job['title'])}</div>"
                        f"<div class='vm-qmeta'>{_job_kind_label(job)} · #{pos} in queue</div>",
                        unsafe_allow_html=True,
                    )
        more = len(active) + len(waiting) - 4
        if st.button(
            "Manage queue" + (f" · {more} more" if more > 0 else ""),
            key="create_open_queue",
            icon=":material/queue_music:",
            use_container_width=True,
        ):
            _open_queue()
            st.rerun(scope="app")


def _queue_page() -> None:
    jobs_now = _poll_jobs()
    _watch_completions(jobs_now)
    active, waiting, finished = _split_jobs(jobs_now)
    if not (active or waiting or finished):
        _empty("Queue is empty", "")
        return

    # Now running
    _section("Now running")
    if active:
        job = active[0]
        with st.container(border=True, key="q-running"):
            c1, c2, c3 = st.columns([0.9, 6, 1.5], vertical_alignment="center")
            c1.markdown(_cover_html(_job_cover_seed(job), job["title"], 1.5), unsafe_allow_html=True)
            left = jobq.remaining_seconds(job, jobs_now)
            c2.markdown(
                f"<div class='vm-kicker'>{_job_kind_label(job)}</div>"
                f"<div class='vm-title' style='font-size:1.15rem;margin:2px 0'>{html.escape(job['title'])}</div>"
                f"<div class='vm-qmeta'>Started {_fmt_when(job.get('started_at', ''))}"
                + (f" · {_fmt_eta(left)} left" if left > 30 else "")
                + "</div>",
                unsafe_allow_html=True,
            )
            if job["status"] == "cancelling":
                c3.button("Stopping…", key=f"q_cancel_{job['id']}", disabled=True, use_container_width=True)
            else:
                c3.button(
                    "Cancel", key=f"q_cancel_{job['id']}", icon=":material/close:",
                    on_click=jobq.cancel, args=(job["id"],), use_container_width=True,
                )
            with st.container(key=f"q-prog-{job['id']}"):
                st.progress(float(job.get("progress", 0.0)), text=_short_message(job.get("message", "")))
    else:
        st.caption("Nothing running")

    # Up next
    st.write("")
    if waiting:
        wait_total = sum(jobq.remaining_seconds(j, jobs_now) for j in active + waiting)
        h1, h2 = st.columns([4, 1.4], vertical_alignment="center")
        h1.markdown(
            f"<div class='vm-section'>Up next · {len(waiting)}</div>"
            f"<div class='vm-qmeta'>All done in {_fmt_eta(wait_total)}</div>",
            unsafe_allow_html=True,
        )
        if len(waiting) > 1:
            h2.button("Clear waiting", key="q_cancel_all", icon=":material/clear_all:",
                      on_click=jobq.cancel_all_waiting, use_container_width=True)
        ahead = sum(jobq.remaining_seconds(j, jobs_now) for j in active)
        for i, job in enumerate(waiting):
            with st.container(border=True, key=f"q-row-{job['id']}"):
                c0, c1, c2, c3 = st.columns([0.35, 0.75, 5.2, 2.6], vertical_alignment="center")
                c0.markdown(f"<div class='vm-qnum'>{i + 1}</div>", unsafe_allow_html=True)
                c1.markdown(_cover_html(_job_cover_seed(job), job["title"], 1.1), unsafe_allow_html=True)
                est = jobq.remaining_seconds(job, jobs_now)
                c2.markdown(
                    f"<div class='vm-title'>{html.escape(job['title'])}</div>"
                    f"<div class='vm-qmeta'>{_job_kind_label(job)} · starts in {_fmt_eta(ahead) if ahead > 30 else 'a moment'}</div>",
                    unsafe_allow_html=True,
                )
                ahead += est
                with c3, st.container(horizontal=True, horizontal_alignment="right", gap="small"):
                    last = len(waiting) - 1
                    st.button(":material/vertical_align_top:", key=f"q_top_{job['id']}", help="Move to the front",
                              disabled=i == 0, on_click=jobq.move, args=(job["id"], -999))
                    st.button(":material/arrow_upward:", key=f"q_up_{job['id']}", help="Move up",
                              disabled=i == 0, on_click=jobq.move, args=(job["id"], -1))
                    st.button(":material/arrow_downward:", key=f"q_down_{job['id']}", help="Move down",
                              disabled=i == last, on_click=jobq.move, args=(job["id"], 1))
                    st.button(":material/close:", key=f"q_rm_{job['id']}", help="Remove from the queue",
                              on_click=jobq.cancel, args=(job["id"],))

    # History
    if finished:
        st.write("")
        h1, h2 = st.columns([4, 1.4], vertical_alignment="center")
        h1.markdown("<div class='vm-section'>Recently finished</div>", unsafe_allow_html=True)
        h2.button("Clear list", key="q_clear", icon=":material/delete_sweep:", on_click=jobq.clear_finished,
                  use_container_width=True)
        labels = {"done": "Done", "failed": "Failed", "cancelled": "Cancelled"}
        for job in finished[:15]:
            with st.container(border=True, key=f"q-hist-{job['id']}"):
                c1, c2, c3 = st.columns([0.75, 5.6, 2.2], vertical_alignment="center")
                c1.markdown(_cover_html(_job_cover_seed(job), job["title"], 1.1), unsafe_allow_html=True)
                took = job.get("took_seconds")
                meta = f"{_job_kind_label(job)} · {_fmt_when(job.get('finished_at', ''))}"
                if took and job["status"] == "done":
                    meta += f" · took {max(1, round(took / 60))} min"
                c2.markdown(
                    f"<div class='vm-title'>{html.escape(job['title'])} "
                    f"<span class='vm-qstatus {job['status']}'>· {labels[job['status']]}</span></div>"
                    f"<div class='vm-qmeta'>{html.escape(meta)}</div>",
                    unsafe_allow_html=True,
                )
                if job["status"] == "failed" and job.get("error"):
                    c2.caption(job["error"][:300])
                with c3, st.container(horizontal=True, horizontal_alignment="right", gap="small"):
                    song_id = job.get("result_song_id")
                    if job["status"] == "done" and song_id in song_by_id:
                        if st.button("Play", key=f"q_play_{job['id']}", icon=":material/play_arrow:"):
                            _trigger_play(song_id, [song_id] + [i for i in all_ids if i != song_id])
                            st.rerun(scope="app")
                    elif job["status"] in ("failed", "cancelled"):
                        st.button("Retry", key=f"q_retry_{job['id']}", icon=":material/refresh:",
                                  on_click=jobq.retry, args=(job["id"],))


# ── Sidebar ───────────────────────────────────────────────────────────────────
NAV = [
    ("Create", ":material/auto_awesome:"),
    ("Queue", ":material/queue_music:"),
    ("Library", ":material/library_music:"),
    ("Albums & Playlists", ":material/album:"),
    ("Now Playing", ":material/graphic_eq:"),
    ("Setup & System", ":material/tune:"),
]

with st.sidebar:
    st.markdown(
        "<div class='vm-brand'><div class='vm-brand-mark'>♪</div>"
        "<div><div class='vm-brand-name'>Vin-Musicator</div><div class='vm-brand-sub'>Local AI Music Studio</div></div></div>",
        unsafe_allow_html=True,
    )
    for item, icon in NAV:
        active = st.session_state["nav"] == item
        slug = item.lower().replace(" & ", "-").replace(" ", "-")
        n_open = sum(1 for j in queue_jobs if j.get("status") in ("queued",) + jobq.ACTIVE)
        label = f"{item} · {n_open}" if item == "Queue" and n_open else item
        st.button(label, key=f"nav-{'on' if active else 'off'}-{slug}", icon=icon, use_container_width=True,
                  on_click=_go_to, args=(item,))

    st.markdown("<div class='vm-side-label'>Your music</div>", unsafe_allow_html=True)
    dot = "#22c55e" if models_ok else "#f59e0b"
    st.markdown(
        f"<div class='vm-side-stats'>{len(songs)} songs · {len(albums)} albums · {len(playlists)} playlists<br>"
        f"<span class='vm-dot' style='background:{dot}'></span>{html.escape(str(sys_info.get('device', '')).upper())}"
        f"{' · ready' if models_ok else ' · models missing'}</div>",
        unsafe_allow_html=True,
    )
    if st.session_state["nav"] not in ("Create", "Queue"):
        _live(_sidebar_queue_status)()


# ── Create ────────────────────────────────────────────────────────────────────
def _add_style_tag() -> None:
    tag = st.session_state.get("style_pick")
    if tag:
        cur = st.session_state.get("create_style", "").strip().rstrip(",")
        if tag.lower() not in cur.lower():
            st.session_state["create_style"] = f"{cur}, {tag}" if cur else tag
    st.session_state["style_pick"] = None


for _msg, _icon in st.session_state.pop("flash", []):
    st.toast(_msg, icon=_icon)

if st.session_state["nav"] == "Create":
    _page_header("Create")
    left, right = st.columns([1.25, 1.0], gap="large")

    with left:
        with st.container(border=True):
            title = st.text_input("Song title", key="create_title", on_change=_save_form_now, placeholder="Give it a name")
            style = st.text_area(
                "Style of music",
                key="create_style", on_change=_save_form_now,
                height=90,
                placeholder="e.g. dreamy indie pop, airy female vocals, 95 BPM",
            )
            st.pills("Add a style", STYLE_SUGGESTIONS, key="style_pick", on_change=_add_style_tag, label_visibility="collapsed")
            instrumental = st.toggle("Instrumental (no vocals)", key="create_instrumental", on_change=_save_form_now)
            if instrumental:
                lyrics = "[Instrumental]"
            else:
                lyrics = st.text_area(
                    "Lyrics",
                    key="create_lyrics", on_change=_save_form_now,
                    height=240,
                    placeholder="[Verse]\n…\n\n[Chorus]\n…",
                    help="Use [Verse], [Chorus], [Bridge], [Outro] tags to shape the song.",
                )

        with st.expander("Advanced options", icon=":material/tune:"):
            c1, c2, c3 = st.columns(3)
            cot = c1.selectbox(
                "CoT Mode",
                ["full", "melody", "off"],
                index=["full", "melody", "off"].index(st.session_state["create_cot"]),
            )
            st.session_state["create_cot"] = cot
            use_random_seed = c2.toggle("Random seed", key="create_random_seed")
            seed_val = c3.number_input("Seed", min_value=0, max_value=2**31 - 1, key="create_seed", disabled=use_random_seed)

            c4, c5 = st.columns(2)
            cfg_scale = c4.slider("CFG Scale", min_value=1.0, max_value=3.0, step=0.05, key="create_cfg")
            max_tokens = c5.number_input("Max tokens (0 = auto)", min_value=0, max_value=16000, step=500, key="create_max_tokens")

            if is_mlx:
                precisions = available_precisions()
                if st.session_state.get("create_precision") not in precisions:
                    st.session_state["create_precision"] = precisions[0]
                precision = st.selectbox(
                    "Precision",
                    precisions,
                    key="create_precision",
                )
                low_vram = False
                device_choice = "auto"
            else:
                precision = "bf16"
                low_vram = st.toggle("Low-VRAM mode", key="create_low_vram")
                device_choice = st.selectbox("Device", ["auto", "cuda", "mps", "xpu", "cpu"], key="create_device")

            abc_override = st.session_state.get("create_abc", "")
            if abc_override:
                st.caption("Remix: reusing the original melody.")
                if st.button("Clear remix melody", icon=":material/close:"):
                    st.session_state["pending_create_abc"] = ""
                    st.rerun()

    with right:
        modes = {steps: (label, desc) for label, (steps, desc) in QUALITY_PRESETS.items()}
        if st.session_state.get("create_ode_steps") not in modes:
            st.session_state["create_ode_steps"] = 8
        ode_steps = st.segmented_control(
            "Mode",
            list(modes),
            format_func=lambda n: modes[n][0],
            key="create_ode_steps",
            required=True,
            width="stretch",
        )
        st.caption(modes[ode_steps][1])
        gen_clicked = st.button(
            "Create song",
            key="generate",
            type="primary",
            icon=":material/auto_awesome:",
            use_container_width=True,
            disabled=not models_ok,
        )
        if not models_ok:
            st.caption("Models aren't installed yet — open **Setup & System**.")


        if gen_clicked:
            actual_seed = random.randint(1, 9999999) if use_random_seed else int(seed_val)
            params = {
                "title": title,
                "style": style,
                "lyrics": lyrics,
                "cot": "full" if (instrumental and not abc_override) else cot,
                "instrumental": bool(instrumental),
                "abc": abc_override or None,
                "seed": actual_seed,
                "cfg_scale": float(cfg_scale),
                "max_new_tokens": int(max_tokens) if max_tokens > 0 else None,
                "device": device_choice,
                "low_vram": bool(low_vram),
                "precision": precision,
                "ode_steps": int(ode_steps),
            }
            _, position = jobq.enqueue(
                "create",
                title=title,
                style=style,
                params=params,
                estimate_seconds=jobq.estimate_create_seconds(int(ode_steps), queue_jobs),
            )
            _flash(_queued_message(title.strip() or "Untitled Track", position), ":material/queue_music:")
            st.rerun()

        _live(_create_queue_panel)()

        latest = songs[0] if songs else None
        if latest:
            st.write("")
            _section("Latest creation")
            with st.container(border=True):
                lc1, lc2 = st.columns([1, 2.1], gap="medium", vertical_alignment="center")
                lc1.markdown(_cover_html(latest["id"], latest["title"], 2.6), unsafe_allow_html=True)
                with lc2:
                    st.markdown(
                        f"<div class='vm-title' style='font-size:1.2rem'>{html.escape(latest['title'])}"
                        f"{_quality_badge(latest)}</div>"
                        f"<div class='vm-hero-meta' style='margin:2px 0 0 0'>{_fmt_duration(latest.get('duration_seconds', 0))} · seed {latest.get('seed', '–')}</div>"
                        + _chips_html(latest.get("style", ""), 3),
                        unsafe_allow_html=True,
                    )
                    with st.container(horizontal=True):
                        if st.button("Play", key="vmplayall-latest", type="primary", icon=":material/play_arrow:"):
                            _trigger_play(latest["id"], all_ids)
                        if _is_draft(latest):
                            _upgrade_button(latest, "latest_upgrade", primary=False, full_width=False)

        recent = [s for s in songs if not latest or s["id"] != latest.get("id")][:6]
        if recent:
            st.write("")
            _section("Recent")
            for s in recent:
                _song_row(s, "recent", all_ids, chips=2)
        elif not latest:
            st.write("")
            _empty("No songs yet", "Your creations will show up here.")


# ── Library ───────────────────────────────────────────────────────────────────
elif st.session_state["nav"] == "Queue":
    _page_header(
        "Queue",
    )
    _live(_queue_page)()


elif st.session_state["nav"] == "Library":
    total = sum(s.get("duration_seconds", 0) for s in songs)
    _page_header("Library", f"{len(songs)} songs · {_fmt_total(total)}")

    f1, f2, f3 = st.columns([3.2, 1.3, 1.2], vertical_alignment="center")
    query = f1.text_input("Search", placeholder="Search title, style, or lyrics…", label_visibility="collapsed", icon=":material/search:")
    view = f2.segmented_control("Filter", ["All", "Favorites", "Drafts"], default="All", key="lib_filter", label_visibility="collapsed")
    sort_by = f3.selectbox("Sort", ["Newest", "Oldest", "Title", "Longest"], key="lib_sort", label_visibility="collapsed")

    q = query.lower().strip()
    filtered = [
        s
        for s in songs
        if (view != "Favorites" or s.get("favorite"))
        and (view != "Drafts" or _is_draft(s))
        and (not q or q in s.get("title", "").lower() or q in s.get("style", "").lower() or q in s.get("lyrics", "").lower())
    ]
    if sort_by == "Oldest":
        filtered = list(reversed(filtered))
    elif sort_by == "Title":
        filtered = sorted(filtered, key=lambda s: s.get("title", "").lower())
    elif sort_by == "Longest":
        filtered = sorted(filtered, key=lambda s: -s.get("duration_seconds", 0))

    st.write("")
    if not filtered:
        _empty("Nothing here yet", "Try another search, or create a new song.")
    order = [s["id"] for s in filtered]
    for song in filtered:
        _song_row(song, "lib", order)


# ── Albums & Playlists ────────────────────────────────────────────────────────
elif st.session_state["nav"] == "Albums & Playlists":
    _page_header("Albums & Playlists")
    song_labels = {s["id"]: f"{s['title']} ({_fmt_duration(s.get('duration_seconds', 0))})" for s in songs}
    tab_albums, tab_playlists = st.tabs([":material/album: Albums", ":material/queue_music: Playlists"])

    def _collection_view(kind: str, items: list[dict]) -> None:
        name_key = "title" if kind == "album" else "name"
        sel_key = f"sel_{kind}_id"
        col_list, col_detail = st.columns([1.0, 2.6], gap="large")

        with col_list:
            with st.popover(f"New {kind}", icon=":material/add:", use_container_width=True):
                if kind == "album":
                    n_title = st.text_input("Album title", placeholder="e.g. Night Sessions", key="na_title")
                    n_artist = st.text_input("Artist", value="Vin-Musicator", key="na_artist")
                    n_genre = st.text_input("Genre / notes", placeholder="Optional", key="na_genre")
                else:
                    n_title = st.text_input("Playlist name", placeholder="e.g. Late Night Mix", key="np_name")
                    n_desc = st.text_input("Description", placeholder="Optional", key="np_desc")
                if st.button("Create", type="primary", key=f"n_{kind}_btn", use_container_width=True) and n_title.strip():
                    created = (
                        create_album(title=n_title, artist=n_artist, genre=n_genre)
                        if kind == "album"
                        else create_playlist(n_title, n_desc)
                    )
                    st.session_state[sel_key] = created["id"]
                    st.rerun()

            if not items:
                st.caption(f"No {kind}s yet.")
                return
            if kind == "playlist":
                if st.button("Sync all MP3s", key="pl_sync_all_mp3", icon=":material/folder_zip:", use_container_width=True, help="Export all playlists to outputs/playlists_mp3/ and remove stale files"):
                    with st.spinner("Converting & syncing playlists to MP3…"):
                        rep = export_playlists_mp3(None, clean_stale_cache=True)
                    _flash(
                        f"Synced {rep['exported_tracks']} MP3s across {len(rep['playlists'])} playlists"
                        + (f" · cleaned {rep['removed_stale_exports'] + rep['removed_stale_caches']} stale files" if (rep['removed_stale_exports'] + rep['removed_stale_caches']) else ""),
                        ":material/check_circle:",
                    )
                    st.rerun()
            sel_id = st.session_state.get(sel_key)
            if not any(c["id"] == sel_id for c in items):
                sel_id = items[0]["id"]
                st.session_state[sel_key] = sel_id
            st.write("")
            for c in items:
                active = c["id"] == sel_id
                label = f"{c[name_key]}  ·  {len(c.get('song_ids', []))}"
                if st.button(
                    label,
                    key=f"coll-{'on' if active else 'off'}-{kind}-{c['id']}",
                    icon=":material/album:" if kind == "album" else ":material/queue_music:",
                    use_container_width=True,
                ):
                    st.session_state[sel_key] = c["id"]
                    st.rerun()

        with col_detail:
            coll = next((c for c in items if c["id"] == st.session_state.get(sel_key)), None)
            if not coll:
                return
            valid_ids = [sid for sid in coll.get("song_ids", []) if sid in song_by_id]
            total_sec = sum(song_by_id[sid].get("duration_seconds", 0) for sid in valid_ids)
            meta = [f"{len(valid_ids)} songs", _fmt_total(total_sec)]
            if kind == "album":
                meta.insert(0, coll.get("artist", ""))
                if coll.get("genre"):
                    meta.append(coll["genre"])
            elif coll.get("description"):
                meta.append(coll["description"])

            h1, h2 = st.columns([1, 2.4], gap="medium", vertical_alignment="bottom")
            h1.markdown(_cover_html(coll["id"], coll[name_key], 3.6), unsafe_allow_html=True)
            with h2:
                st.markdown(
                    f"<div class='vm-kicker'>{kind}</div>"
                    f"<div class='vm-hero-title'>{html.escape(coll[name_key])}</div>"
                    f"<div class='vm-hero-meta'>{html.escape(' · '.join(m for m in meta if m))}</div>",
                    unsafe_allow_html=True,
                )
                with st.container(horizontal=True):
                    if st.button("Play", key=f"vmplayall-{kind}-{coll['id']}", type="primary", icon=":material/play_arrow:", disabled=not valid_ids):
                        _trigger_play(valid_ids[0], valid_ids)
                    if st.button("Shuffle", key=f"shuffle-{kind}-{coll['id']}", icon=":material/shuffle:", disabled=not valid_ids):
                        shuffled = random.sample(valid_ids, len(valid_ids))
                        _trigger_play(shuffled[0], shuffled)
                    with st.popover("Download ZIP", icon=":material/download:", disabled=not valid_ids):
                        dl_songs = [song_by_id[sid] for sid in valid_ids]
                        for fmt, mime in (("mp3", "audio/mpeg"), ("flac", "audio/flac"), ("wav", "audio/wav")):
                            st.download_button(
                                f"Download {fmt.upper()} (.zip)",
                                data=lambda s=dl_songs, n=coll[name_key], f=fmt: (p := build_collection_zip(n, s, f)) and p.read_bytes() or b"",
                                file_name=f"{coll[name_key]} ({fmt.upper()}).zip",
                                mime="application/zip",
                                key=f"zip_dl_{kind}_{coll['id']}_{fmt}",
                                on_click="ignore",
                                icon=":material/folder_zip:",
                                use_container_width=True,
                            )
                    if kind == "playlist":
                        if st.button("Export MP3s", key=f"exp-mp3-{coll['id']}", icon=":material/download:", disabled=not valid_ids, help="Convert playlist to outputs/playlists_mp3/"):
                            with st.spinner("Converting playlist to MP3…"):
                                rep = export_playlists_mp3(coll["id"], clean_stale_cache=True)
                            _flash(f"Exported {rep['exported_tracks']} MP3s to outputs/playlists_mp3/", ":material/check_circle:")
                            st.rerun()
                    with st.popover("Add songs", icon=":material/add:"):
                        available = [sid for sid in song_labels if sid not in set(valid_ids)]
                        if not available:
                            st.caption(f"Every song is already in this {kind}.")
                        else:
                            picked = st.multiselect("Songs", options=available, format_func=lambda sid: song_labels[sid], key=f"{kind}_pick_{coll['id']}")
                            if st.button("Add selected", key=f"{kind}_add_btn_{coll['id']}", type="primary", use_container_width=True) and picked:
                                for sid in picked:
                                    (append_song_to_album if kind == "album" else add_song_to_playlist)(coll["id"], sid)
                                st.rerun()
                    with st.popover(":material/delete:", help=f"Delete {kind}"):
                        st.caption(f"Delete '{coll[name_key]}'? Songs stay in your library.")
                        if st.button("Delete", key=f"del_{kind}_{coll['id']}", type="primary"):
                            (delete_album if kind == "album" else delete_playlist)(coll["id"])
                            st.rerun()

            st.write("")
            if not valid_ids:
                _empty(f"This {kind} is empty", "Use 'Add songs' to fill it up.")
            for idx, sid in enumerate(valid_ids, start=1):
                if _song_row(song_by_id[sid], f"{kind}{coll['id']}", valid_ids, index=idx, removable=True, menu=False, chips=3):
                    (remove_song_from_album if kind == "album" else remove_song_from_playlist)(coll["id"], sid)
                    st.rerun()

    with tab_albums:
        _collection_view("album", albums)
    with tab_playlists:
        _collection_view("playlist", playlists)


# ── Now Playing ───────────────────────────────────────────────────────────────
elif st.session_state["nav"] == "Now Playing":
    np_id = st.session_state.get("now_playing_id")
    current = song_by_id.get(np_id) if np_id else None
    current = current or (songs[0] if songs else None)

    if not current:
        _page_header("Now Playing", "Nothing playing yet.")
        _empty("No songs yet", "")
    else:
        st.write("")
        left, right = st.columns([1.0, 1.45], gap="large")
        with left:
            st.markdown(_cover_html(current["id"], current["title"], 7.5), unsafe_allow_html=True)
            st.markdown(
                f"<div class='vm-kicker' style='margin-top:20px'>Now playing{_quality_badge(current, show_studio=True)}</div>"
                f"<div class='vm-hero-title'>{html.escape(current['title'])}</div>"
                f"<div class='vm-hero-meta'>{_fmt_duration(current.get('duration_seconds', 0))} · "
                f"{_fmt_date(current.get('created_at', ''))} · seed {current.get('seed', '–')}</div>"
                + _chips_html(current.get("style", ""), 8, wrap=True),
                unsafe_allow_html=True,
            )
            st.write("")
            with st.container(horizontal=True):
                if st.button("Play", key="vmplayall-np", type="primary", icon=":material/play_arrow:"):
                    _trigger_play(current["id"], st.session_state.get("play_order") or all_ids)
                fav = bool(current.get("favorite"))
                if st.button("Favorited" if fav else "Favorite", key="np_fav", icon=":material/favorite:" if fav else ":material/favorite_border:"):
                    toggle_favorite(current["id"])
                    st.rerun()
                if st.button("Remix", key="np_remix", icon=":material/auto_awesome:"):
                    _remix(current)
                    st.rerun()
            if _is_draft(current):
                _upgrade_button(current, "np_upgrade")
            else:
                draft_file = Path(current.get("output_dir", "")) / "audio-draft.flac"
                if draft_file.is_file():
                    with st.expander("Compare with draft", icon=":material/compare_arrows:"):
                        st.markdown("**Studio**")
                        st.audio(current["audio_path"], format="audio/flac")
                        st.markdown("**Draft**")
                        st.audio(str(draft_file), format="audio/flac")
            with st.expander("Rename, add to collection & download", icon=":material/library_add:"):
                _section("Rename")
                _render_rename_song(current, f"np_{current['id']}")
                _section("Add to")
                _render_collection_picker(current, f"np_{current['id']}", albums, playlists)
                _section("Download")
                _render_downloads(current, f"np_{current['id']}")

        with right:
            t_lyrics, t_next = st.tabs([":material/lyrics: Lyrics", ":material/queue_music: Up next"])
            with t_lyrics:
                if current.get("lyrics"):
                    timing = load_timing(current)
                    st.markdown(_lyrics_html(current["lyrics"], timing, current["id"]), unsafe_allow_html=True)
                    if current["id"] in LYRICS_STATE:
                        st.caption("Syncing lyrics…")
                    elif timing and not timing.get("ok"):
                        st.caption("Couldn't match these lyrics to the vocals.")
                    elif not timing and can_sync(current):
                        if st.button("Sync lyrics", key=f"sync_ly_{current['id']}", icon=":material/lyrics:"):
                            jobq.enqueue("lyrics", title=current["title"], style=current.get("style", ""), params={},
                                         song_id=current["id"], estimate_seconds=45.0)
                            st.rerun()
                else:
                    _empty("Instrumental", "This track has no lyrics.")
                if current.get("style"):
                    with st.expander("Full style prompt"):
                        st.caption(current["style"])
            with t_next:
                order = [sid for sid in (st.session_state.get("play_order") or all_ids) if sid in song_by_id]
                start = order.index(current["id"]) if current["id"] in order else -1
                upcoming = order[start + 1:] + order[: max(start, 0)]
                if not upcoming:
                    st.caption("Nothing else in the queue.")
                for i, sid in enumerate(upcoming, start=1):
                    _song_row(song_by_id[sid], "np", order, index=i, chips=2)


# ── Setup & System ────────────────────────────────────────────────────────────
elif st.session_state["nav"] == "Setup & System":
    _page_header("Setup & System")

    stats = [
        ("Status", "Ready" if models_ok else "Models missing"),
        ("Backend", str(sys_info.get("backend", "–")).upper()),
        ("Device", str(sys_info.get("device", "–")).upper()),
        ("Songs", str(len(songs))),
    ]
    for col, (label, value) in zip(st.columns(4), stats):
        col.markdown(
            f"<div class='vm-stat'><div class='vm-stat-label'>{label}</div><div class='vm-stat-value'>{html.escape(value)}</div></div>",
            unsafe_allow_html=True,
        )
    st.write("")

    with st.container(border=True):
        _section("Device setup")
        recommended = detect_recommended_profile()
        active_prof = get_active_profile()
        profile_ids = list(PROFILES.keys())
        selected_prof = st.selectbox(
            "Target hardware",
            profile_ids,
            index=profile_ids.index(active_prof),
            format_func=lambda pid: f"{PROFILES[pid]['label']}" + (" (Detected)" if pid == recommended else ""),
        )
        spec = PROFILES[selected_prof]
        st.caption(spec["description"])
        prune_unused = st.toggle("Remove unused backend packages & model weights", value=True)

        b1, b2 = st.columns([1.4, 1])
        if b1.button("Apply & optimize environment", type="primary", icon=":material/bolt:", use_container_width=True):
            engine.unload()
            log_box = st.empty()
            try:
                apply_profile(
                    selected_prof,
                    prune_unused_models=prune_unused,
                    on_log=lambda m: log_box.info(m),
                )
                st.success("Environment updated. Restart Streamlit if you switched backends.")
            except Exception as exc:
                st.error(f"Setup failed: {exc}")
        if b2.button("Unload model from memory", icon=":material/memory:", use_container_width=True):
            engine.unload()
            st.toast("Model unloaded.", icon=":material/check:")

    c1, c2 = st.columns(2)
    with c1, st.expander("Runtime details", icon=":material/info:"):
        st.json(sys_info)
    with c2, st.expander("Paths", icon=":material/folder:"):
        st.code(
            "\n".join(
                [
                    f"Project : {PROJECT_DIR}",
                    f"Model   : {sys_info.get('model_dir', '')}",
                    f"HF Cache: {HF_CACHE_DIR}",
                    f"Outputs : {OUTPUTS_DIR}",
                    f"HF_HOME : {os.environ.get('HF_HOME', '')}",
                ]
            ),
            language="text",
        )

_mount_bottom_player(songs)
_persist_draft_state()
