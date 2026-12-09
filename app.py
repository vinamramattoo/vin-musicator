"""Vin-Musicator — Local AI music, playlist, and album generator powered by YuE2."""
from __future__ import annotations

import os
import random
from pathlib import Path

# Keep all caches inside the project folder before importing torch/transformers.
import studio.config  # noqa: F401
import streamlit as st

from studio.config import HF_CACHE_DIR, OUTPUTS_DIR, PROJECT_DIR, YUE2_MODEL_DIR, YUE2_VAE_DIR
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
    remove_song_from_playlist,
    save_draft_state,
    toggle_favorite,
)

st.set_page_config(page_title="Vin-Musicator", layout="wide")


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
        "create_low_vram": True,
        "create_device": "auto",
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


_init_state()
engine = get_engine()
songs = list_songs()
albums = list_albums()
playlists = list_playlists()
sys_info = get_system_info()
models_ok = sys_info["models"]["yue2_3b"] and sys_info["models"]["yue2_vae"]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Vin-Musicator")
    nav_options = ["Create", "Albums & Playlists", "Library", "System"]
    st.session_state["nav"] = st.radio(
        "Navigation",
        nav_options,
        index=nav_options.index(st.session_state["nav"]) if st.session_state["nav"] in nav_options else 0,
        label_visibility="collapsed",
    )
    st.caption(
        f"{len(songs)} songs · {len(albums)} albums · {len(playlists)} playlists · "
        f"{sys_info['default_device'].upper()}"
    )

    if st.session_state["now_playing_id"]:
        playing = get_song(st.session_state["now_playing_id"])
        if playing and Path(playing["audio_path"]).is_file():
            st.divider()
            st.markdown(f"**Now Playing:** {playing['title']}")
            st.audio(playing["audio_path"])


# ── Create ────────────────────────────────────────────────────────────────────
if st.session_state["nav"] == "Create":
    st.header("Create")
    left, right = st.columns([1.2, 1.0], gap="large")

    with left:
        title = st.text_input("Title", key="create_title")
        instrumental = st.checkbox("Instrumental", key="create_instrumental")
        style = st.text_area("Style", key="create_style", height=85)
        lyrics = "" if instrumental else st.text_area("Lyrics", key="create_lyrics", height=200)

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
            low_vram = c6.checkbox("Low-VRAM Mode", key="create_low_vram")
            device_choice = st.selectbox("Device", ["auto", "mps", "cpu"], key="create_device")
            abc_override = st.text_area("ABC Score (optional)", key="create_abc", height=120)

    with right:
        b1, b2 = st.columns(2)
        gen_clicked = b1.button("Generate", type="primary", use_container_width=True)
        plan_clicked = b2.button("Plan Score", use_container_width=True)

        if plan_clicked:
            if not models_ok:
                st.error("Models missing in models/.")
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
                st.error("Models missing in models/.")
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
            st.subheader(song["title"])
            st.caption(f"{_fmt_duration(song['duration_seconds'])} · CoT {song['cot']} · Seed {song['seed']}")
            if Path(song["audio_path"]).is_file():
                st.audio(song["audio_path"])
                _render_downloads(song, f"recent_{song['id']}")
            abc_txt = _read_abc(song)
            if abc_txt:
                with st.expander("ABC Score"):
                    st.code(abc_txt, language="text")
            if playlists:
                pl_map = {p["name"]: p["id"] for p in playlists}
                sel_pl = st.selectbox("Playlist", list(pl_map.keys()), key="recent_pl_sel")
                if st.button("Add to Playlist", key="recent_pl_add"):
                    add_song_to_playlist(pl_map[sel_pl], song["id"])
                    st.toast(f"Added to {sel_pl}")


# ── Albums & Playlists ────────────────────────────────────────────────────────
elif st.session_state["nav"] == "Albums & Playlists":
    st.header("Albums & Playlists")
    tab_album, tab_playlist, tab_manage = st.tabs(["Album", "Playlist", "Manage"])

    with tab_album:
        c1, c2 = st.columns(2)
        alb_title = c1.text_input("Album Title", value="Untitled Album")
        alb_artist = c2.text_input("Artist", value="Vin-Musicator")
        alb_genre = st.text_input("Base Style", value="English, indie pop, warm vocals, guitars and drums")

        c3, c4, c5 = st.columns(3)
        track_count = c3.number_input("Tracks", min_value=2, max_value=10, value=3, step=1)
        alb_low_vram = c4.checkbox("Low-VRAM Mode", value=True, key="alb_lv")
        alb_max_tokens = c5.number_input("Max Tokens / Track (0 = auto)", min_value=0, max_value=16000, value=0, step=500, key="alb_mt")

        track_specs = []
        for idx in range(int(track_count)):
            with st.expander(f"Track {idx + 1}", expanded=(idx == 0)):
                tc1, tc2 = st.columns([3, 1])
                t_title = tc1.text_input("Title", value=f"Track {idx + 1}", key=f"alb_t_title_{idx}")
                t_inst = tc2.checkbox("Instrumental", value=False, key=f"alb_t_inst_{idx}")
                t_style = st.text_input("Style Addition", value="", key=f"alb_t_style_{idx}")
                t_lyrics = "" if t_inst else st.text_area("Lyrics", value="", height=90, key=f"alb_t_lyr_{idx}")
                combined_style = f"{alb_genre}, {t_style}".strip(", ")
                track_specs.append({"title": t_title, "style": combined_style, "lyrics": t_lyrics})

        if st.button("Generate Album", type="primary", use_container_width=True):
            if not models_ok:
                st.error("Models missing in models/.")
            else:
                album = create_album(title=alb_title, artist=alb_artist, genre=alb_genre)
                overall_prog = st.progress(0.0, text="0%")
                track_prog = st.progress(0.0, text="0%")
                status_box = st.empty()
                for idx, spec in enumerate(track_specs):
                    overall_prog.progress(idx / len(track_specs), text=f"Track {idx + 1}/{len(track_specs)}: {spec['title']}")

                    def _t_upd(msg: str, val: float) -> None:
                        p = min(max(val, 0.0), 1.0)
                        track_prog.progress(p, text=f"{int(p * 100)}%")
                        status_box.markdown(f"**Background:** {msg}")

                    res = engine.generate_song(
                        title=f"{alb_title}-{idx + 1:02d}-{spec['title']}",
                        style=spec["style"],
                        lyrics=spec["lyrics"],
                        cot="full",
                        seed=random.randint(1, 9999999),
                        max_new_tokens=alb_max_tokens if alb_max_tokens > 0 else None,
                        low_vram=alb_low_vram,
                        on_stage=_t_upd,
                    )
                    song = add_song(
                        title=spec["title"],
                        style=spec["style"],
                        lyrics=spec["lyrics"],
                        cot="full",
                        seed=res["seed"],
                        audio_path=res["audio_path"],
                        output_dir=res["output_dir"],
                        duration_seconds=res["duration_seconds"],
                        album_id=album["id"],
                        track_number=idx + 1,
                    )
                    append_song_to_album(album["id"], song["id"])
                overall_prog.progress(1.0, text="100%")
                status_box.markdown("**Background:** Album complete.")
                st.success(f"Album '{alb_title}' saved.")

    with tab_playlist:
        pl_name = st.text_input("Playlist Name", value="New Mix")
        c1, c2 = st.columns(2)
        pl_count = c1.number_input("Tracks", min_value=2, max_value=10, value=3, step=1, key="pl_cnt")
        pl_low_vram = c2.checkbox("Low-VRAM Mode", value=True, key="pl_lv")

        pl_specs = []
        for idx in range(int(pl_count)):
            with st.expander(f"Track {idx + 1}", expanded=(idx == 0)):
                pt = st.text_input("Title", value=f"Mix Track {idx + 1}", key=f"pl_t_{idx}")
                ps = st.text_input("Style", value="Instrumental, lo-fi chill, 80 BPM", key=f"pl_s_{idx}")
                ply = st.text_area("Lyrics (optional)", value="", height=80, key=f"pl_l_{idx}")
                pl_specs.append({"title": pt, "style": ps, "lyrics": ply})

        if st.button("Generate Playlist", type="primary", use_container_width=True):
            if not models_ok:
                st.error("Models missing in models/.")
            else:
                pl = create_playlist(pl_name)
                overall_prog = st.progress(0.0, text="0%")
                track_prog = st.progress(0.0, text="0%")
                status_box = st.empty()
                for idx, spec in enumerate(pl_specs):
                    overall_prog.progress(idx / len(pl_specs), text=f"Track {idx + 1}/{len(pl_specs)}: {spec['title']}")

                    def _pl_upd(msg: str, val: float) -> None:
                        p = min(max(val, 0.0), 1.0)
                        track_prog.progress(p, text=f"{int(p * 100)}%")
                        status_box.markdown(f"**Background:** {msg}")

                    res = engine.generate_song(
                        title=spec["title"],
                        style=spec["style"],
                        lyrics=spec["lyrics"],
                        cot="full",
                        seed=random.randint(1, 9999999),
                        low_vram=pl_low_vram,
                        on_stage=_pl_upd,
                    )
                    song = add_song(
                        title=spec["title"],
                        style=spec["style"],
                        lyrics=spec["lyrics"],
                        cot="full",
                        seed=res["seed"],
                        audio_path=res["audio_path"],
                        output_dir=res["output_dir"],
                        duration_seconds=res["duration_seconds"],
                    )
                    add_song_to_playlist(pl["id"], song["id"])
                overall_prog.progress(1.0, text="100%")
                status_box.markdown("**Background:** Playlist complete.")
                st.success(f"Playlist '{pl_name}' saved.")

    with tab_manage:
        col_a, col_p = st.columns(2, gap="large")
        with col_a:
            st.subheader("Albums")
            if not albums:
                st.caption("No albums yet.")
            for alb in albums:
                with st.expander(f"{alb['title']} — {alb.get('artist', '')} ({len(alb.get('song_ids', []))})", expanded=True):
                    for sid in alb.get("song_ids", []):
                        s = get_song(sid)
                        if s:
                            r1, r2 = st.columns([4, 1])
                            r1.write(f"{s.get('track_number', '•')}. {s['title']} ({_fmt_duration(s['duration_seconds'])})")
                            if r2.button("Play", key=f"alb_play_{alb['id']}_{sid}"):
                                st.session_state["now_playing_id"] = sid
                                st.rerun()
                    if st.button("Delete Album", key=f"del_alb_{alb['id']}"):
                        delete_album(alb["id"])
                        st.rerun()

        with col_p:
            st.subheader("Playlists")
            with st.form("new_pl_form"):
                np_name = st.text_input("New Playlist Name")
                if st.form_submit_button("Create") and np_name.strip():
                    create_playlist(np_name)
                    st.rerun()

            if not playlists:
                st.caption("No playlists yet.")
            for pl in playlists:
                with st.expander(f"{pl['name']} ({len(pl.get('song_ids', []))})", expanded=True):
                    for sid in pl.get("song_ids", []):
                        s = get_song(sid)
                        if s:
                            r1, r2, r3 = st.columns([3, 1, 1])
                            r1.write(f"{s['title']} ({_fmt_duration(s['duration_seconds'])})")
                            if r2.button("Play", key=f"pl_play_{pl['id']}_{sid}"):
                                st.session_state["now_playing_id"] = sid
                                st.rerun()
                            if r3.button("Remove", key=f"pl_rm_{pl['id']}_{sid}"):
                                remove_song_from_playlist(pl["id"], sid)
                                st.rerun()
                    if st.button("Delete Playlist", key=f"del_pl_{pl['id']}"):
                        delete_playlist(pl["id"])
                        st.rerun()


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
        st.caption("No tracks found.")

    for song in filtered:
        st.divider()
        top1, top2, top3, top4, top5 = st.columns([3.5, 1, 1, 1, 1])
        top1.markdown(f"**{song['title']}** · {_fmt_duration(song.get('duration_seconds', 0))} · `{song.get('cot', 'full')}`")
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

        st.caption(song.get("style", ""))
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

        if playlists:
            pl_map = {p["name"]: p["id"] for p in playlists}
            ac1, ac2 = st.columns([3, 1])
            p_sel = ac1.selectbox("Playlist", list(pl_map.keys()), key=f"lib_pl_sel_{song['id']}", label_visibility="collapsed")
            if ac2.button("Add to Playlist", key=f"lib_pl_btn_{song['id']}", use_container_width=True):
                add_song_to_playlist(pl_map[p_sel], song["id"])
                st.toast(f"Added to {p_sel}")


# ── System ────────────────────────────────────────────────────────────────────
elif st.session_state["nav"] == "System":
    st.header("System")
    c1, c2 = st.columns(2)
    with c1:
        st.json(sys_info)
        if st.button("Unload Model from Memory"):
            engine.unload()
            st.success("Model unloaded.")
    with c2:
        st.code(
            "\n".join(
                [
                    f"Project : {PROJECT_DIR}",
                    f"Model   : {YUE2_MODEL_DIR}",
                    f"VAE     : {YUE2_VAE_DIR}",
                    f"HF Cache: {HF_CACHE_DIR}",
                    f"Outputs : {OUTPUTS_DIR}",
                    f"HF_HOME : {os.environ.get('HF_HOME', '')}",
                ]
            ),
            language="text",
        )

_persist_draft_state()
