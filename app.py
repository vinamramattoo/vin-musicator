"""Vin-Musicator — Local AI music, playlist, and album studio."""
from __future__ import annotations

import os
import random
from pathlib import Path

# Keep all caches inside the project folder before importing MLX/PyTorch.
import studio.config  # noqa: F401
import streamlit as st

from studio.config import HF_CACHE_DIR, OUTPUTS_DIR, PROJECT_DIR
from studio.engine import StudioEngine, convert_audio_on_demand, get_system_info
from studio.library import (
    add_song,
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
    save_draft_state,
    toggle_favorite,
)
from studio.setup import PROFILES, apply_profile, detect_recommended_profile, get_active_profile

st.set_page_config(page_title="Vin-Musicator", layout="wide")

st.markdown(
    """
<style>
    .block-container { padding-top: 2rem; max-width: 1180px; }
    .vm-card {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .vm-meta { color: #94a3b8; font-size: 0.84rem; margin-bottom: 0.45rem; }
    .vm-pill {
        display: inline-block;
        padding: 0.12rem 0.5rem;
        border-radius: 6px;
        font-size: 0.75rem;
        background: rgba(255, 255, 255, 0.07);
        color: #cbd5e1;
        margin-right: 0.35rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_engine() -> StudioEngine:
    return StudioEngine()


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
        "create_ode_steps": 32,
        "last_generated": None,
    }
    if not st.session_state.get("_draft_loaded"):
        saved = load_draft_state()
        for k, v in saved.items():
            if k in defaults and v is not None:
                defaults[k] = v
        if saved.get("last_generated_id") and st.session_state.get("last_generated") is None:
            found = get_song(saved["last_generated_id"])
            if found:
                defaults["last_generated"] = found
        st.session_state["_draft_loaded"] = True

    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "pending_create_abc" in st.session_state:
        st.session_state["create_abc"] = st.session_state.pop("pending_create_abc")


def _persist_draft_state() -> None:
    snapshot = {k: st.session_state.get(k) for k in PERSISTED_KEYS}
    last_song = st.session_state.get("last_generated")
    snapshot["last_generated_id"] = last_song.get("id") if isinstance(last_song, dict) else None
    if st.session_state.get("_last_saved_snapshot") != snapshot:
        save_draft_state(snapshot)
        st.session_state["_last_saved_snapshot"] = snapshot


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    return f"{sec // 60}:{sec % 60:02d}"


def _read_abc(song: dict) -> str:
    abc_file = Path(song.get("output_dir", "")) / "score.abc"
    return abc_file.read_text(encoding="utf-8") if abc_file.is_file() else ""


def _render_downloads(song: dict, key_prefix: str) -> None:
    audio_path = Path(song["audio_path"])
    if not audio_path.is_file():
        st.warning("Audio file missing.")
        return
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        "FLAC",
        data=audio_path.read_bytes(),
        file_name=f"{song['title']}.flac",
        mime="audio/flac",
        key=f"{key_prefix}_flac",
        use_container_width=True,
    )
    for col, ext, mime in ((c2, "mp3", "audio/mpeg"), (c3, "wav", "audio/wav")):
        target = audio_path.with_suffix(f".{ext}")
        if target.is_file():
            col.download_button(
                ext.upper(),
                data=target.read_bytes(),
                file_name=f"{song['title']}.{ext}",
                mime=mime,
                key=f"{key_prefix}_dl_{ext}",
                use_container_width=True,
            )
        elif col.button(f"Export {ext.upper()}", key=f"{key_prefix}_mk_{ext}", use_container_width=True):
            convert_audio_on_demand(audio_path, ext)
            st.rerun()


def _render_collection_picker(song: dict, key_prefix: str, albums: list[dict], playlists: list[dict]) -> None:
    """Allow adding any song directly to an Album or Playlist."""
    c_alb, c_pl = st.columns(2)
    with c_alb:
        if albums:
            alb_map = {a["title"]: a["id"] for a in albums}
            a1, a2 = st.columns([2.5, 1])
            sel_alb = a1.selectbox("Album", list(alb_map.keys()), key=f"{key_prefix}_alb_sel", label_visibility="collapsed")
            if a2.button("+ Album", key=f"{key_prefix}_alb_add", use_container_width=True):
                append_song_to_album(alb_map[sel_alb], song["id"])
                st.toast(f"Added to album '{sel_alb}'")
        else:
            st.caption("No albums yet — create one in Albums & Playlists.")

    with c_pl:
        if playlists:
            pl_map = {p["name"]: p["id"] for p in playlists}
            p1, p2 = st.columns([2.5, 1])
            sel_pl = p1.selectbox("Playlist", list(pl_map.keys()), key=f"{key_prefix}_pl_sel", label_visibility="collapsed")
            if p2.button("+ Playlist", key=f"{key_prefix}_pl_add", use_container_width=True):
                add_song_to_playlist(pl_map[sel_pl], song["id"])
                st.toast(f"Added to playlist '{sel_pl}'")
        else:
            st.caption("No playlists yet — create one in Albums & Playlists.")


_init_state()
engine = get_engine()
songs = list_songs()
albums = list_albums()
playlists = list_playlists()
sys_info = get_system_info()
models_ok = bool(sys_info.get("ready"))
is_mlx = sys_info.get("backend") == "mlx"

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Vin-Musicator")
    nav_options = ["Create", "Library", "Albums & Playlists", "Setup & System"]
    st.session_state["nav"] = st.radio(
        "Navigation",
        nav_options,
        index=nav_options.index(st.session_state["nav"]) if st.session_state["nav"] in nav_options else 0,
        label_visibility="collapsed",
    )
    st.caption(
        f"{len(songs)} songs · {len(albums)} albums · {len(playlists)} playlists · "
        f"{sys_info['device'].upper()}"
    )

    if st.session_state["now_playing_id"]:
        playing = get_song(st.session_state["now_playing_id"])
        if playing and Path(playing["audio_path"]).is_file():
            st.divider()
            st.markdown(f"**Now Playing:** {playing['title']}")
            st.caption(_fmt_duration(playing.get("duration_seconds", 0)))
            st.audio(playing["audio_path"])


# ── Create ────────────────────────────────────────────────────────────────────
if st.session_state["nav"] == "Create":
    st.header("Create")
    left, right = st.columns([1.2, 1.0], gap="large")

    with left:
        title = st.text_input("Title", key="create_title")
        instrumental = st.checkbox("Instrumental", key="create_instrumental")
        style = st.text_area("Style", key="create_style", height=85)
        lyrics = "" if instrumental else st.text_area("Lyrics", key="create_lyrics", height=210)

        with st.expander("Options", expanded=False):
            c1, c2, c3 = st.columns(3)
            cot = c1.selectbox(
                "CoT Mode",
                ["full", "melody", "off"],
                index=["full", "melody", "off"].index(st.session_state["create_cot"]),
            )
            st.session_state["create_cot"] = cot
            use_random_seed = c2.checkbox("Random Seed", key="create_random_seed")
            seed_val = c3.number_input("Seed", min_value=0, max_value=2**31 - 1, key="create_seed", disabled=use_random_seed)

            c4, c5, c6 = st.columns(3)
            cfg_scale = c4.slider("CFG Scale", min_value=1.0, max_value=3.0, step=0.05, key="create_cfg")
            max_tokens = c5.number_input(
                "Max Tokens (0 = auto)",
                min_value=0,
                max_value=16000,
                step=500,
                key="create_max_tokens",
            )
            ode_steps = c6.selectbox("ODE Steps", [32, 16, 8], key="create_ode_steps")

            if is_mlx:
                precision = st.selectbox("MLX Precision", ["8bit", "bf16", "4bit"], key="create_precision")
                low_vram = False
                device_choice = "auto"
            else:
                precision = "bf16"
                low_vram = st.checkbox("Low-VRAM Mode", key="create_low_vram")
                device_choice = st.selectbox("Device", ["auto", "cuda", "mps", "xpu", "cpu"], key="create_device")

            abc_override = st.text_area("ABC Score (optional)", key="create_abc", height=120)

    with right:
        b1, b2 = st.columns(2)
        gen_clicked = b1.button("Generate", type="primary", use_container_width=True)
        plan_clicked = b2.button("Plan Score", use_container_width=True)

        if plan_clicked:
            if not models_ok:
                st.error("Models not ready. Open Setup & System.")
            else:
                prog = st.progress(0.0, text="0%")
                status_box = st.empty()

                def _upd_plan(msg: str, val: float) -> None:
                    p = min(max(val, 0.0), 1.0)
                    prog.progress(p, text=f"{int(p * 100)}%")
                    status_box.markdown(f"**Background:** {msg}")

                actual_seed = random.randint(1, 9999999) if use_random_seed else int(seed_val)
                try:
                    plan_res = engine.plan_score(
                        style=style,
                        lyrics=lyrics,
                        cot=cot,
                        abc=abc_override or None,
                        seed=actual_seed,
                        cfg_scale=cfg_scale,
                        device=device_choice,
                        low_vram=low_vram,
                        precision=precision,
                        ode_steps=ode_steps,
                        on_stage=_upd_plan,
                    )
                    st.session_state["pending_create_abc"] = plan_res["abc"]
                    st.session_state["pending_plan_notice"] = True
                    st.rerun()
                except Exception as exc:
                    st.error(f"Plan failed: {exc}")

        if st.session_state.pop("pending_plan_notice", False):
            st.success("ABC score updated in Options.")

        if gen_clicked:
            if not models_ok:
                st.error("Models not ready. Open Setup & System.")
            else:
                prog = st.progress(0.0, text="0%")
                status_box = st.empty()

                def _upd_gen(msg: str, val: float) -> None:
                    p = min(max(val, 0.0), 1.0)
                    prog.progress(p, text=f"{int(p * 100)}%")
                    status_box.markdown(f"**Background:** {msg}")

                actual_seed = random.randint(1, 9999999) if use_random_seed else int(seed_val)
                try:
                    res = engine.generate_song(
                        title=title,
                        style=style,
                        lyrics=lyrics,
                        cot=cot,
                        abc=abc_override or None,
                        seed=actual_seed,
                        cfg_scale=cfg_scale,
                        max_new_tokens=max_tokens if max_tokens > 0 else None,
                        device=device_choice,
                        low_vram=low_vram,
                        precision=precision,
                        ode_steps=ode_steps,
                        on_stage=_upd_gen,
                    )
                    saved = add_song(
                        title=title,
                        style=style,
                        lyrics=lyrics,
                        cot=cot,
                        seed=res["seed"],
                        audio_path=res["audio_path"],
                        output_dir=res["output_dir"],
                        duration_seconds=res["duration_seconds"],
                    )
                    st.session_state["last_generated"] = saved
                    st.session_state["now_playing_id"] = saved["id"]
                    prog.progress(1.0, text="100%")
                    status_box.markdown("**Background:** Done.")
                except Exception as exc:
                    st.error(f"Generation failed: {exc}")

        if st.session_state["last_generated"]:
            song = st.session_state["last_generated"]
            st.markdown('<div class="vm-card">', unsafe_allow_html=True)
            st.subheader(song["title"])
            st.markdown(
                f'<div class="vm-meta">'
                f'<span class="vm-pill">{_fmt_duration(song["duration_seconds"])}</span>'
                f'<span class="vm-pill">CoT {song["cot"]}</span>'
                f'<span class="vm-pill">Seed {song["seed"]}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            if Path(song["audio_path"]).is_file():
                st.audio(song["audio_path"])
                _render_downloads(song, f"recent_{song['id']}")
            abc_txt = _read_abc(song)
            if abc_txt:
                with st.expander("ABC Score"):
                    st.code(abc_txt, language="text")
            st.divider()
            _render_collection_picker(song, f"recent_{song['id']}", albums, playlists)
            st.markdown("</div>", unsafe_allow_html=True)


# ── Library ───────────────────────────────────────────────────────────────────
elif st.session_state["nav"] == "Library":
    st.header("Library")
    f1, f2 = st.columns([3, 1])
    query = f1.text_input("Search", placeholder="Title, style, or lyrics")
    only_fav = f2.checkbox("Favorites only", value=False)

    filtered = [
        s
        for s in songs
        if (not only_fav or s.get("favorite"))
        and (
            not query.strip()
            or query.lower() in s.get("title", "").lower()
            or query.lower() in s.get("style", "").lower()
            or query.lower() in s.get("lyrics", "").lower()
        )
    ]

    if not filtered:
        st.caption("No tracks yet. Generate one in Create.")

    for song in filtered:
        st.markdown('<div class="vm-card">', unsafe_allow_html=True)
        top1, top2, top3, top4, top5 = st.columns([3.5, 0.9, 0.9, 0.9, 0.9])
        top1.markdown(f"**{song['title']}**")
        top1.markdown(
            f'<div class="vm-meta">'
            f'<span class="vm-pill">{_fmt_duration(song.get("duration_seconds", 0))}</span>'
            f'<span class="vm-pill">{song.get("cot", "full")}</span>'
            f"{song.get('style', '')}"
            f"</div>",
            unsafe_allow_html=True,
        )
        if top2.button("Play", key=f"lib_play_{song['id']}", use_container_width=True):
            st.session_state["now_playing_id"] = song["id"]
            st.rerun()
        fav_label = "Unfav" if song.get("favorite") else "Fav"
        if top3.button(fav_label, key=f"lib_fav_{song['id']}", use_container_width=True):
            toggle_favorite(song["id"])
            st.rerun()
        if top4.button("Remix", key=f"lib_remix_{song['id']}", use_container_width=True):
            st.session_state["create_title"] = f"{song['title']} (Remix)"
            st.session_state["create_style"] = song.get("style", "")
            st.session_state["create_lyrics"] = song.get("lyrics", "")
            st.session_state["create_cot"] = "melody"
            st.session_state["create_abc"] = _read_abc(song)
            st.session_state["nav"] = "Create"
            st.rerun()
        if top5.button("Delete", key=f"lib_del_{song['id']}", use_container_width=True):
            delete_song(song["id"])
            st.rerun()

        if Path(song["audio_path"]).is_file():
            st.audio(song["audio_path"])
            _render_downloads(song, f"lib_{song['id']}")

        det1, det2 = st.columns(2)
        if song.get("lyrics"):
            with det1.expander("Lyrics"):
                st.text(song["lyrics"])
        abc_txt = _read_abc(song)
        if abc_txt:
            with det2.expander("ABC Score"):
                st.code(abc_txt, language="text")

        _render_collection_picker(song, f"lib_{song['id']}", albums, playlists)
        st.markdown("</div>", unsafe_allow_html=True)


# ── Albums & Playlists ────────────────────────────────────────────────────────
elif st.session_state["nav"] == "Albums & Playlists":
    st.header("Albums & Playlists")
    tab_albums, tab_playlists = st.tabs(["Albums", "Playlists"])
    song_by_id = {s["id"]: s for s in songs}
    song_labels = {s["id"]: f"{s['title']} ({_fmt_duration(s.get('duration_seconds', 0))})" for s in songs}

    with tab_albums:
        with st.form("new_album_form"):
            c1, c2, c3 = st.columns([2, 1.5, 2])
            na_title = c1.text_input("New Album Title", placeholder="e.g. Night Sessions")
            na_artist = c2.text_input("Artist", value="Vin-Musicator")
            na_genre = c3.text_input("Genre / Notes", placeholder="Optional")
            if st.form_submit_button("Create Album") and na_title.strip():
                create_album(title=na_title, artist=na_artist, genre=na_genre)
                st.rerun()

        if not albums:
            st.caption("No albums yet. Create one above, then add songs from your Library.")

        for alb in albums:
            existing_ids = set(alb.get("song_ids", []))
            with st.expander(f"{alb['title']} — {alb.get('artist', '')} ({len(existing_ids)} tracks)", expanded=True):
                if alb.get("genre"):
                    st.caption(alb["genre"])
                for idx, sid in enumerate(alb.get("song_ids", []), start=1):
                    s = song_by_id.get(sid)
                    if s:
                        r1, r2, r3 = st.columns([4, 1, 1])
                        r1.write(f"{idx}. {s['title']} ({_fmt_duration(s['duration_seconds'])})")
                        if r2.button("Play", key=f"alb_play_{alb['id']}_{sid}", use_container_width=True):
                            st.session_state["now_playing_id"] = sid
                            st.rerun()
                        if r3.button("Remove", key=f"alb_rm_{alb['id']}_{sid}", use_container_width=True):
                            remove_song_from_album(alb["id"], sid)
                            st.rerun()

                available = [sid for sid in song_labels if sid not in existing_ids]
                if available:
                    ac1, ac2 = st.columns([3.5, 1])
                    picked = ac1.multiselect(
                        "Add songs from Library",
                        options=available,
                        format_func=lambda sid: song_labels[sid],
                        key=f"alb_pick_{alb['id']}",
                        label_visibility="collapsed",
                        placeholder="Select songs from Library to add...",
                    )
                    if ac2.button("Add Selected", key=f"alb_add_btn_{alb['id']}", use_container_width=True) and picked:
                        for sid in picked:
                            append_song_to_album(alb["id"], sid)
                        st.rerun()

                if st.button("Delete Album", key=f"del_alb_{alb['id']}"):
                    delete_album(alb["id"])
                    st.rerun()

    with tab_playlists:
        with st.form("new_pl_form"):
            c1, c2 = st.columns([2, 3])
            np_name = c1.text_input("New Playlist Name", placeholder="e.g. Late Night Mix")
            np_desc = c2.text_input("Description", placeholder="Optional")
            if st.form_submit_button("Create Playlist") and np_name.strip():
                create_playlist(np_name, np_desc)
                st.rerun()

        if not playlists:
            st.caption("No playlists yet. Create one above, then add songs from your Library.")

        for pl in playlists:
            existing_ids = set(pl.get("song_ids", []))
            with st.expander(f"{pl['name']} ({len(existing_ids)} tracks)", expanded=True):
                if pl.get("description"):
                    st.caption(pl["description"])
                for idx, sid in enumerate(pl.get("song_ids", []), start=1):
                    s = song_by_id.get(sid)
                    if s:
                        r1, r2, r3 = st.columns([4, 1, 1])
                        r1.write(f"{idx}. {s['title']} ({_fmt_duration(s['duration_seconds'])})")
                        if r2.button("Play", key=f"pl_play_{pl['id']}_{sid}", use_container_width=True):
                            st.session_state["now_playing_id"] = sid
                            st.rerun()
                        if r3.button("Remove", key=f"pl_rm_{pl['id']}_{sid}", use_container_width=True):
                            remove_song_from_playlist(pl["id"], sid)
                            st.rerun()

                available = [sid for sid in song_labels if sid not in existing_ids]
                if available:
                    pc1, pc2 = st.columns([3.5, 1])
                    picked = pc1.multiselect(
                        "Add songs from Library",
                        options=available,
                        format_func=lambda sid: song_labels[sid],
                        key=f"pl_pick_{pl['id']}",
                        label_visibility="collapsed",
                        placeholder="Select songs from Library to add...",
                    )
                    if pc2.button("Add Selected", key=f"pl_add_btn_{pl['id']}", use_container_width=True) and picked:
                        for sid in picked:
                            add_song_to_playlist(pl["id"], sid)
                        st.rerun()

                if st.button("Delete Playlist", key=f"del_pl_{pl['id']}"):
                    delete_playlist(pl["id"])
                    st.rerun()


# ── Setup & System ────────────────────────────────────────────────────────────
elif st.session_state["nav"] == "Setup & System":
    st.header("Setup & System")

    st.subheader("Device Setup")
    recommended = detect_recommended_profile()
    active_prof = get_active_profile()
    profile_ids = list(PROFILES.keys())
    selected_prof = st.selectbox(
        "Target Hardware",
        profile_ids,
        index=profile_ids.index(active_prof),
        format_func=lambda pid: f"{PROFILES[pid]['label']}" + (" (Detected)" if pid == recommended else ""),
    )
    spec = PROFILES[selected_prof]
    st.caption(spec["description"])
    prune_unused = st.checkbox("Remove unused backend packages & model weights", value=True)

    if st.button("Apply & Optimize Environment", type="primary"):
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

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Runtime")
        st.json(sys_info)
        if st.button("Unload Model from Memory"):
            engine.unload()
            st.success("Model unloaded.")
    with c2:
        st.subheader("Paths")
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

_persist_draft_state()
