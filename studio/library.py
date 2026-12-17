"""Persistent JSON library for generated songs, playlists, and albums."""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import LIBRARY_DIR, ensure_dirs

SONGS_FILE = LIBRARY_DIR / "songs.json"
PLAYLISTS_FILE = LIBRARY_DIR / "playlists.json"
ALBUMS_FILE = LIBRARY_DIR / "albums.json"
DRAFT_FILE = LIBRARY_DIR / "draft_state.json"


def load_draft_state() -> dict[str, Any]:
    ensure_dirs()
    if not DRAFT_FILE.exists():
        return {}
    try:
        data = json.loads(DRAFT_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_draft_state(state: dict[str, Any]) -> None:
    ensure_dirs()
    tmp = DRAFT_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, DRAFT_FILE)


def _load_json(path: Path, default: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ensure_dirs()
    if not path.exists():
        return list(default)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else list(default)
    except (json.JSONDecodeError, OSError):
        return list(default)


def _save_json(path: Path, data: list[dict[str, Any]]) -> None:
    ensure_dirs()
    # Atomic replace: the background worker and the app both write these files.
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def slugify(text: str, fallback: str = "track") -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", text.strip().lower()).strip("-")
    return slug[:48] or fallback


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


# ── Songs ────────────────────────────────────────────────────────────────────

def list_songs() -> list[dict[str, Any]]:
    songs = _load_json(SONGS_FILE, [])
    return sorted(songs, key=lambda s: s.get("created_at", ""), reverse=True)


def get_song(song_id: str) -> dict[str, Any] | None:
    return next((s for s in list_songs() if s.get("id") == song_id), None)


def add_song(
    *,
    title: str,
    style: str,
    lyrics: str,
    cot: str,
    seed: int | None,
    audio_path: str,
    output_dir: str,
    duration_seconds: float,
    album_id: str | None = None,
    track_number: int | None = None,
    favorite: bool = False,
    ode_steps: int | None = None,
) -> dict[str, Any]:
    songs = _load_json(SONGS_FILE, [])
    entry = {
        "id": str(uuid.uuid4())[:8],
        "title": title.strip() or "Untitled Track",
        "style": style,
        "lyrics": lyrics,
        "cot": cot,
        "seed": seed,
        "audio_path": audio_path,
        "output_dir": output_dir,
        "duration_seconds": round(float(duration_seconds), 2),
        "album_id": album_id,
        "track_number": track_number,
        "favorite": favorite,
        "created_at": now_iso(),
    }
    if ode_steps is not None:
        entry["ode_steps"] = int(ode_steps)
    songs.append(entry)
    _save_json(SONGS_FILE, songs)
    return entry


def update_song(song_id: str, **fields: Any) -> dict[str, Any] | None:
    songs = _load_json(SONGS_FILE, [])
    updated = None
    for song in songs:
        if song.get("id") == song_id:
            song.update(fields)
            updated = song
            break
    _save_json(SONGS_FILE, songs)
    return updated


def rename_song(song_id: str, title: str) -> dict[str, Any] | None:
    cleaned = title.strip()
    if not cleaned:
        return None
    return update_song(song_id, title=cleaned)


def toggle_favorite(song_id: str) -> bool:
    songs = _load_json(SONGS_FILE, [])
    new_state = False
    for song in songs:
        if song.get("id") == song_id:
            new_state = not bool(song.get("favorite", False))
            song["favorite"] = new_state
            break
    _save_json(SONGS_FILE, songs)
    return new_state


def delete_song(song_id: str) -> None:
    all_songs = _load_json(SONGS_FILE, [])
    target = next((s for s in all_songs if s.get("id") == song_id), None)
    songs = [s for s in all_songs if s.get("id") != song_id]
    _save_json(SONGS_FILE, songs)
    # Remove any cached converted audio files (.mp3/.wav) for the deleted song
    if target and target.get("output_dir"):
        out_dir = Path(target["output_dir"])
        if out_dir.is_dir():
            for ext in ("*.mp3", "*.wav"):
                for cached in out_dir.glob(ext):
                    cached.unlink(missing_ok=True)
    # Remove from playlists and albums
    playlists = _load_json(PLAYLISTS_FILE, [])
    for pl in playlists:
        pl["song_ids"] = [sid for sid in pl.get("song_ids", []) if sid != song_id]
    _save_json(PLAYLISTS_FILE, playlists)

    albums = _load_json(ALBUMS_FILE, [])
    for alb in albums:
        alb["song_ids"] = [sid for sid in alb.get("song_ids", []) if sid != song_id]
    _save_json(ALBUMS_FILE, albums)


# ── Playlists ────────────────────────────────────────────────────────────────

def list_playlists() -> list[dict[str, Any]]:
    return sorted(_load_json(PLAYLISTS_FILE, []), key=lambda p: p.get("created_at", ""), reverse=True)


def create_playlist(name: str, description: str = "", song_ids: list[str] | None = None) -> dict[str, Any]:
    playlists = _load_json(PLAYLISTS_FILE, [])
    entry = {
        "id": str(uuid.uuid4())[:8],
        "name": name.strip() or "New Playlist",
        "description": description.strip(),
        "song_ids": list(song_ids or []),
        "created_at": now_iso(),
    }
    playlists.append(entry)
    _save_json(PLAYLISTS_FILE, playlists)
    return entry


def add_song_to_playlist(playlist_id: str, song_id: str) -> None:
    playlists = _load_json(PLAYLISTS_FILE, [])
    for pl in playlists:
        if pl.get("id") == playlist_id:
            ids = pl.setdefault("song_ids", [])
            if song_id not in ids:
                ids.append(song_id)
            break
    _save_json(PLAYLISTS_FILE, playlists)


def remove_song_from_playlist(playlist_id: str, song_id: str) -> None:
    playlists = _load_json(PLAYLISTS_FILE, [])
    for pl in playlists:
        if pl.get("id") == playlist_id:
            pl["song_ids"] = [sid for sid in pl.get("song_ids", []) if sid != song_id]
            break
    _save_json(PLAYLISTS_FILE, playlists)


def delete_playlist(playlist_id: str) -> None:
    playlists = [p for p in _load_json(PLAYLISTS_FILE, []) if p.get("id") != playlist_id]
    _save_json(PLAYLISTS_FILE, playlists)


# ── Albums ───────────────────────────────────────────────────────────────────

def list_albums() -> list[dict[str, Any]]:
    return sorted(_load_json(ALBUMS_FILE, []), key=lambda a: a.get("created_at", ""), reverse=True)


def create_album(
    *,
    title: str,
    artist: str,
    genre: str,
    description: str = "",
    cover_emoji: str = "💿",
    accent_color: str = "#8B5CF6",
    song_ids: list[str] | None = None,
) -> dict[str, Any]:
    albums = _load_json(ALBUMS_FILE, [])
    entry = {
        "id": str(uuid.uuid4())[:8],
        "title": title.strip() or "Untitled Album",
        "artist": artist.strip() or "YuE2 Studio",
        "genre": genre.strip(),
        "description": description.strip(),
        "cover_emoji": cover_emoji,
        "accent_color": accent_color,
        "song_ids": list(song_ids or []),
        "created_at": now_iso(),
    }
    albums.append(entry)
    _save_json(ALBUMS_FILE, albums)
    return entry


def append_song_to_album(album_id: str, song_id: str) -> None:
    albums = _load_json(ALBUMS_FILE, [])
    for alb in albums:
        if alb.get("id") == album_id:
            ids = alb.setdefault("song_ids", [])
            if song_id not in ids:
                ids.append(song_id)
            break
    _save_json(ALBUMS_FILE, albums)


def remove_song_from_album(album_id: str, song_id: str) -> None:
    albums = _load_json(ALBUMS_FILE, [])
    for alb in albums:
        if alb.get("id") == album_id:
            alb["song_ids"] = [sid for sid in alb.get("song_ids", []) if sid != song_id]
            break
    _save_json(ALBUMS_FILE, albums)


def delete_album(album_id: str) -> None:
    albums = [a for a in _load_json(ALBUMS_FILE, []) if a.get("id") != album_id]
    _save_json(ALBUMS_FILE, albums)
