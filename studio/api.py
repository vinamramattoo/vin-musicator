"""HTTP REST API for Vin-Musicator.

Shares the persistent ``library/jobs.json`` queue and ``studio.worker``
background process with the Streamlit UI, so songs submitted via the API
(individually or in bulk) appear live in the UI's Queue and Library pages.

Run standalone::

    .venv/bin/python -m studio.api --host 127.0.0.1 --port 8502

Or start the Studio UI (``./run_studio.sh``), which also launches this API
server in the background on ``http://127.0.0.1:8502`` by default.
"""
from __future__ import annotations

import argparse
import os
import random
import socket
import threading
from pathlib import Path
from typing import Any, Literal

import anyio

from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route

# Keep all caches inside the project folder before importing MLX/PyTorch.
from . import config  # noqa: F401
from . import jobs as jobq
from .engine import (
    QUALITY_PRESETS,
    STUDIO_STEPS,
    active_backend,
    available_precisions,
    build_collection_zip,
    convert_audio_on_demand,
    estimate_render_seconds,
    export_playlists_mp3,
    get_system_info,
)
from .library import (
    add_song_to_playlist,
    create_playlist,
    get_song,
    list_albums,
    list_playlists,
    list_songs,
    remove_song_from_playlist,
    rename_song,
)

DEFAULT_API_HOST = os.environ.get("VIN_API_HOST", "127.0.0.1")
DEFAULT_API_PORT = int(os.environ.get("VIN_API_PORT", "8502"))

_MODE_STEPS = {label.lower(): steps for label, (steps, _desc) in QUALITY_PRESETS.items()}


class SongCreateRequest(BaseModel):
    title: str = "Untitled Track"
    style: str = ""
    lyrics: str = ""
    instrumental: bool = False
    mode: Literal["draft", "studio"] = "studio"
    ode_steps: int | None = Field(default=None, ge=1, le=128)
    cot: Literal["full", "melody", "off"] = "full"
    abc: str | None = None
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)
    cfg_scale: float | None = Field(default=1.0, ge=0.5, le=5.0)
    max_new_tokens: int | None = Field(default=None, ge=0, le=16000)
    precision: str | None = None
    device: Literal["auto", "cuda", "mps", "xpu", "cpu"] = "auto"
    low_vram: bool = False
    front: bool = False
    playlist_id: str | None = None
    playlist: str | None = None


class BulkSongCreateRequest(BaseModel):
    songs: list[SongCreateRequest] = Field(..., min_length=1, max_length=500)
    front: bool = False
    playlist_id: str | None = None
    playlist: str | None = None


class PlaylistCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    song_ids: list[str] = Field(default_factory=list)


class PlaylistAddSongRequest(BaseModel):
    song_id: str = Field(..., min_length=1)


class SongUpdateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class UpgradeRequest(BaseModel):
    ode_steps: int = Field(default=STUDIO_STEPS, ge=1, le=128)
    precision: str | None = None
    device: Literal["auto", "cuda", "mps", "xpu", "cpu"] = "auto"
    low_vram: bool = False
    front: bool = False


def _default_precision() -> str:
    return available_precisions()[0] if active_backend() == "mlx" else "bf16"


def _error(status_code: int, message: str, details: Any = None) -> JSONResponse:
    payload: dict[str, Any] = {"error": message}
    if details is not None:
        payload["details"] = details
    return JSONResponse(payload, status_code=status_code)


async def _parse_json(request: Request) -> tuple[Any, JSONResponse | None]:
    try:
        return await request.json(), None
    except Exception:
        return None, _error(400, "Invalid JSON request body.")


def _enrich_job(job: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
    out = dict(job)
    if out.get("status") in ("queued",) + jobq.ACTIVE:
        out["remaining_seconds"] = round(jobq.remaining_seconds(job, history), 1)
    return out


def _resolve_playlist_id(
    playlist_id: str | None,
    playlist_name: str | None,
) -> tuple[str | None, JSONResponse | None]:
    if playlist_id and playlist_id.strip():
        pid = playlist_id.strip()
        if not any(p.get("id") == pid for p in list_playlists()):
            return None, _error(404, f"Playlist '{pid}' not found.")
        return pid, None
    if playlist_name and playlist_name.strip():
        name = playlist_name.strip()
        existing = next((p for p in list_playlists() if p.get("name", "").strip().lower() == name.lower()), None)
        if existing:
            return existing["id"], None
        created = create_playlist(name)
        return created["id"], None
    return None, None


def _enqueue_song(
    req: SongCreateRequest,
    history: list[dict[str, Any]],
    *,
    front_override: bool | None = None,
    playlist_id: str | None = None,
) -> tuple[dict[str, Any], int]:
    ode_steps = int(req.ode_steps) if req.ode_steps is not None else _MODE_STEPS.get(req.mode, STUDIO_STEPS)
    actual_seed = int(req.seed) if req.seed is not None else random.randint(1, 9999999)
    has_abc = bool(req.abc and req.abc.strip())
    lyrics = "[Instrumental]" if req.instrumental else req.lyrics
    cot = "full" if (req.instrumental and not has_abc) else req.cot
    title = req.title.strip() or "Untitled Track"
    params = {
        "title": title,
        "style": req.style,
        "lyrics": lyrics,
        "cot": cot,
        "instrumental": bool(req.instrumental),
        "abc": req.abc.strip() if has_abc else None,
        "seed": actual_seed,
        "cfg_scale": float(req.cfg_scale) if req.cfg_scale is not None else 1.0,
        "max_new_tokens": int(req.max_new_tokens) if req.max_new_tokens and req.max_new_tokens > 0 else None,
        "device": req.device,
        "low_vram": bool(req.low_vram),
        "precision": req.precision or _default_precision(),
        "ode_steps": ode_steps,
    }
    front = req.front if front_override is None else front_override
    return jobq.enqueue(
        "create",
        title=title,
        style=req.style,
        params=params,
        playlist_id=playlist_id,
        estimate_seconds=jobq.estimate_create_seconds(ode_steps, history),
        front=front,
    )


def _validate_song_content(req: SongCreateRequest) -> str | None:
    if not req.style.strip() and not req.lyrics.strip() and not (req.abc and req.abc.strip()):
        return "Provide at least one of 'style', 'lyrics', or 'abc'."
    return None


# ── Route handlers ───────────────────────────────────────────────────────────

async def health(_request: Request) -> JSONResponse:
    jobs = jobq.list_jobs()
    counts = {
        "running": sum(1 for j in jobs if j.get("status") in jobq.ACTIVE),
        "queued": sum(1 for j in jobs if j.get("status") == "queued"),
        "done": sum(1 for j in jobs if j.get("status") == "done"),
        "failed": sum(1 for j in jobs if j.get("status") == "failed"),
        "cancelled": sum(1 for j in jobs if j.get("status") == "cancelled"),
    }
    try:
        sys_info = get_system_info()
        backend = active_backend()
        models_ready = bool(sys_info.get("models_ready"))
    except Exception:
        backend = "unknown"
        models_ready = False
    return JSONResponse({
        "status": "ok",
        "worker_alive": jobq.worker_alive(),
        "backend": backend,
        "models_ready": models_ready,
        "queue": counts,
    })


async def create_song(request: Request) -> JSONResponse:
    body, err = await _parse_json(request)
    if err:
        return err
    if not isinstance(body, dict):
        return _error(400, "Expected a JSON object.")
    try:
        req = SongCreateRequest.model_validate(body)
    except ValidationError as exc:
        return _error(422, "Validation error.", exc.errors())

    content_err = _validate_song_content(req)
    if content_err:
        return _error(422, content_err)

    playlist_id, pl_err = _resolve_playlist_id(req.playlist_id, req.playlist)
    if pl_err:
        return pl_err

    history = jobq.list_jobs()
    job, position = _enqueue_song(req, history, playlist_id=playlist_id)
    return JSONResponse({"job": _enrich_job(job, history), "position": position}, status_code=202)


async def create_songs_bulk(request: Request) -> JSONResponse:
    body, err = await _parse_json(request)
    if err:
        return err
    if isinstance(body, list):
        body = {"songs": body}
    elif not isinstance(body, dict):
        return _error(400, "Expected a JSON object with 'songs' list or a JSON array.")

    try:
        req = BulkSongCreateRequest.model_validate(body)
    except ValidationError as exc:
        return _error(422, "Validation error.", exc.errors())

    for idx, item in enumerate(req.songs):
        content_err = _validate_song_content(item)
        if content_err:
            return _error(422, f"Item {idx}: {content_err}")

    default_pid, pl_err = _resolve_playlist_id(req.playlist_id, req.playlist)
    if pl_err:
        return pl_err

    resolved_pids: list[str | None] = []
    for item in req.songs:
        if item.playlist_id or item.playlist:
            pid, item_err = _resolve_playlist_id(item.playlist_id, item.playlist)
            if item_err:
                return item_err
            resolved_pids.append(pid)
        else:
            resolved_pids.append(default_pid)

    history = jobq.list_jobs()
    results: list[dict[str, Any]] = []
    if req.front:
        # Enqueue in reverse so the submitted order is preserved at the front of the queue.
        for item, pid in reversed(list(zip(req.songs, resolved_pids))):
            job, position = _enqueue_song(item, history, front_override=True, playlist_id=pid)
            results.append({"job": _enrich_job(job, history), "position": position})
        results.reverse()
    else:
        for item, pid in zip(req.songs, resolved_pids):
            job, position = _enqueue_song(item, history, front_override=False, playlist_id=pid)
            results.append({"job": _enrich_job(job, history), "position": position})

    return JSONResponse({"count": len(results), "jobs": results}, status_code=202)


async def get_queue(request: Request) -> JSONResponse:
    status_filter = request.query_params.get("status")
    jobs = jobq.list_jobs()
    counts = {
        "running": sum(1 for j in jobs if j.get("status") in jobq.ACTIVE),
        "queued": sum(1 for j in jobs if j.get("status") == "queued"),
        "done": sum(1 for j in jobs if j.get("status") == "done"),
        "failed": sum(1 for j in jobs if j.get("status") == "failed"),
        "cancelled": sum(1 for j in jobs if j.get("status") == "cancelled"),
    }
    filtered = jobs if not status_filter else [j for j in jobs if j.get("status") == status_filter]
    return JSONResponse({
        "worker_alive": jobq.worker_alive(),
        "counts": counts,
        "jobs": [_enrich_job(j, jobs) for j in filtered],
    })


async def get_queue_job(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    jobs = jobq.list_jobs()
    job = next((j for j in jobs if j.get("id") == job_id), None)
    if not job:
        return _error(404, f"Job '{job_id}' not found.")
    payload = _enrich_job(job, jobs)
    if job.get("result_song_id"):
        payload["audio_url"] = f"/api/songs/{job['result_song_id']}/audio"
    return JSONResponse(payload)


async def cancel_queue_job(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    jobs = jobq.list_jobs()
    if not any(j.get("id") == job_id for j in jobs):
        return _error(404, f"Job '{job_id}' not found.")
    jobq.cancel(job_id)
    updated = jobq.list_jobs()
    job = next((j for j in updated if j.get("id") == job_id), None)
    return JSONResponse({"job": _enrich_job(job, updated) if job else None})


async def retry_queue_job(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    jobs = jobq.list_jobs()
    old = next((j for j in jobs if j.get("id") == job_id), None)
    if not old:
        return _error(404, f"Job '{job_id}' not found.")
    if old.get("status") not in jobq.FINISHED:
        return _error(409, f"Job '{job_id}' is '{old.get('status')}' and cannot be retried.")
    new_job = jobq.retry(job_id)
    updated = jobq.list_jobs()
    return JSONResponse({"job": _enrich_job(new_job, updated) if new_job else None}, status_code=202)


async def clear_queue_finished(_request: Request) -> JSONResponse:
    jobq.clear_finished()
    return JSONResponse({"status": "ok"})


async def api_list_songs(request: Request) -> JSONResponse:
    q = (request.query_params.get("q") or "").strip().lower()
    try:
        limit = max(1, min(int(request.query_params.get("limit", "100")), 500))
        offset = max(0, int(request.query_params.get("offset", "0")))
    except ValueError:
        return _error(400, "Invalid 'limit' or 'offset' query parameter.")

    songs = list_songs()
    if q:
        songs = [
            s for s in songs
            if q in s.get("title", "").lower()
            or q in s.get("style", "").lower()
            or q in s.get("lyrics", "").lower()
        ]
    total = len(songs)
    page = songs[offset: offset + limit]
    return JSONResponse({
        "total": total,
        "limit": limit,
        "offset": offset,
        "songs": [{**s, "audio_url": f"/api/songs/{s['id']}/audio"} for s in page],
    })


async def api_get_song(request: Request) -> JSONResponse:
    song_id = request.path_params["song_id"]
    song = get_song(song_id)
    if not song:
        return _error(404, f"Song '{song_id}' not found.")
    return JSONResponse({**song, "audio_url": f"/api/songs/{song['id']}/audio"})


async def api_update_song(request: Request) -> JSONResponse:
    song_id = request.path_params["song_id"]
    if not get_song(song_id):
        return _error(404, f"Song '{song_id}' not found.")
    body, err = await _parse_json(request)
    if err:
        return err
    if not isinstance(body, dict):
        return _error(400, "Expected a JSON object.")
    try:
        req = SongUpdateRequest.model_validate(body)
    except ValidationError as exc:
        return _error(422, "Validation error.", exc.errors())
    updated = rename_song(song_id, req.title)
    if not updated:
        return _error(422, "Title cannot be empty.")
    return JSONResponse({**updated, "audio_url": f"/api/songs/{updated['id']}/audio"})


async def api_get_song_audio(request: Request) -> Any:
    song_id = request.path_params["song_id"]
    song = get_song(song_id)
    if not song:
        return _error(404, f"Song '{song_id}' not found.")

    flac_path = Path(song.get("audio_path", ""))
    if not flac_path.is_file():
        return _error(404, f"Audio file for song '{song_id}' not found on disk.")

    fmt = (request.query_params.get("format") or "flac").lower().lstrip(".")
    if fmt not in ("flac", "mp3", "wav"):
        return _error(400, "Unsupported format. Use 'flac', 'mp3', or 'wav'.")

    target = convert_audio_on_demand(flac_path, fmt)
    if not target or not target.is_file():
        return _error(500, f"Could not convert audio to '{fmt}' (is ffmpeg installed?).")

    media_types = {"flac": "audio/flac", "mp3": "audio/mpeg", "wav": "audio/wav"}
    return FileResponse(path=str(target), media_type=media_types[fmt], filename=target.name)


async def api_upgrade_song(request: Request) -> JSONResponse:
    song_id = request.path_params["song_id"]
    song = get_song(song_id)
    if not song:
        return _error(404, f"Song '{song_id}' not found.")
    if song_id in jobq.active_upgrade_ids():
        return _error(409, f"Song '{song_id}' already has an upgrade queued or running.")

    body: dict[str, Any] = {}
    raw = await request.body()
    if raw:
        parsed, err = await _parse_json(request)
        if err:
            return err
        if not isinstance(parsed, dict):
            return _error(400, "Expected a JSON object.")
        body = parsed

    try:
        req = UpgradeRequest.model_validate(body)
    except ValidationError as exc:
        return _error(422, "Validation error.", exc.errors())

    history = jobq.list_jobs()
    job, position = jobq.enqueue(
        "upgrade",
        title=song["title"],
        style=song.get("style", ""),
        song_id=song_id,
        params={
            "ode_steps": req.ode_steps,
            "precision": req.precision or _default_precision(),
            "device": req.device,
            "low_vram": req.low_vram,
        },
        estimate_seconds=estimate_render_seconds(song, req.ode_steps),
        front=req.front,
    )
    return JSONResponse({"job": _enrich_job(job, history), "position": position}, status_code=202)


async def api_list_playlists(_request: Request) -> JSONResponse:
    playlists = list_playlists()
    return JSONResponse({"playlists": playlists})


async def api_create_playlist(request: Request) -> JSONResponse:
    body, err = await _parse_json(request)
    if err:
        return err
    if not isinstance(body, dict):
        return _error(400, "Expected a JSON object.")
    try:
        req = PlaylistCreateRequest.model_validate(body)
    except ValidationError as exc:
        return _error(422, "Validation error.", exc.errors())

    playlist = create_playlist(req.name, description=req.description, song_ids=req.song_ids)
    return JSONResponse({"playlist": playlist}, status_code=201)


async def api_get_playlist(request: Request) -> JSONResponse:
    playlist_id = request.path_params["playlist_id"]
    playlist = next((p for p in list_playlists() if p.get("id") == playlist_id), None)
    if not playlist:
        return _error(404, f"Playlist '{playlist_id}' not found.")
    return JSONResponse({"playlist": playlist})


async def api_add_song_to_playlist(request: Request) -> JSONResponse:
    playlist_id = request.path_params["playlist_id"]
    if not any(p.get("id") == playlist_id for p in list_playlists()):
        return _error(404, f"Playlist '{playlist_id}' not found.")
    body, err = await _parse_json(request)
    if err:
        return err
    if not isinstance(body, dict):
        return _error(400, "Expected a JSON object.")
    try:
        req = PlaylistAddSongRequest.model_validate(body)
    except ValidationError as exc:
        return _error(422, "Validation error.", exc.errors())
    if not get_song(req.song_id):
        return _error(404, f"Song '{req.song_id}' not found.")

    add_song_to_playlist(playlist_id, req.song_id)
    updated = next((p for p in list_playlists() if p.get("id") == playlist_id), None)
    return JSONResponse({"playlist": updated})


async def api_remove_song_from_playlist(request: Request) -> JSONResponse:
    playlist_id = request.path_params["playlist_id"]
    song_id = request.path_params["song_id"]
    if not any(p.get("id") == playlist_id for p in list_playlists()):
        return _error(404, f"Playlist '{playlist_id}' not found.")
    remove_song_from_playlist(playlist_id, song_id)
    updated = next((p for p in list_playlists() if p.get("id") == playlist_id), None)
    return JSONResponse({"playlist": updated})


async def api_export_all_playlists_mp3(_request: Request) -> JSONResponse:
    report = await anyio.to_thread.run_sync(lambda: export_playlists_mp3(None, clean_stale_cache=True))
    return JSONResponse(report)


async def api_export_playlist_mp3(request: Request) -> JSONResponse:
    playlist_id = request.path_params["playlist_id"]
    if not any(p.get("id") == playlist_id for p in list_playlists()):
        return _error(404, f"Playlist '{playlist_id}' not found.")
    report = await anyio.to_thread.run_sync(lambda: export_playlists_mp3(playlist_id, clean_stale_cache=True))
    return JSONResponse(report)


async def _download_collection_zip(name: str, song_ids: list[str], fmt: str) -> Any:
    if fmt not in ("mp3", "flac", "wav"):
        return _error(400, "Unsupported format. Use 'mp3', 'flac', or 'wav'.")
    song_map = {s["id"]: s for s in list_songs()}
    songs = [song_map[sid] for sid in song_ids if sid in song_map]
    if not songs:
        return _error(404, "No valid songs found in this collection.")
    zip_path = await anyio.to_thread.run_sync(lambda: build_collection_zip(name, songs, fmt))
    if not zip_path or not zip_path.is_file():
        return _error(500, f"Could not build ZIP archive in '{fmt}'.")
    return FileResponse(path=str(zip_path), media_type="application/zip", filename=f"{name}.zip")


async def api_download_playlist_zip(request: Request) -> Any:
    playlist_id = request.path_params["playlist_id"]
    playlist = next((p for p in list_playlists() if p.get("id") == playlist_id), None)
    if not playlist:
        return _error(404, f"Playlist '{playlist_id}' not found.")
    fmt = (request.query_params.get("format") or "mp3").lower().lstrip(".")
    return await _download_collection_zip(playlist.get("name") or "Playlist", playlist.get("song_ids", []), fmt)


async def api_download_album_zip(request: Request) -> Any:
    album_id = request.path_params["album_id"]
    album = next((a for a in list_albums() if a.get("id") == album_id), None)
    if not album:
        return _error(404, f"Album '{album_id}' not found.")
    fmt = (request.query_params.get("format") or "mp3").lower().lstrip(".")
    return await _download_collection_zip(album.get("title") or "Album", album.get("song_ids", []), fmt)


def create_app() -> Starlette:
    routes = [
        Route("/health", health, methods=["GET"]),
        Route("/api/health", health, methods=["GET"]),
        Route("/api/songs", api_list_songs, methods=["GET"]),
        Route("/api/songs", create_song, methods=["POST"]),
        Route("/api/songs/bulk", create_songs_bulk, methods=["POST"]),
        Route("/api/songs/{song_id}", api_get_song, methods=["GET"]),
        Route("/api/songs/{song_id}", api_update_song, methods=["PATCH"]),
        Route("/api/songs/{song_id}/audio", api_get_song_audio, methods=["GET"]),
        Route("/api/songs/{song_id}/upgrade", api_upgrade_song, methods=["POST"]),
        Route("/api/playlists", api_list_playlists, methods=["GET"]),
        Route("/api/playlists", api_create_playlist, methods=["POST"]),
        Route("/api/playlists/export-mp3", api_export_all_playlists_mp3, methods=["POST"]),
        Route("/api/playlists/{playlist_id}", api_get_playlist, methods=["GET"]),
        Route("/api/playlists/{playlist_id}/download", api_download_playlist_zip, methods=["GET"]),
        Route("/api/playlists/{playlist_id}/export-mp3", api_export_playlist_mp3, methods=["POST"]),
        Route("/api/albums/{album_id}/download", api_download_album_zip, methods=["GET"]),
        Route("/api/playlists/{playlist_id}/songs", api_add_song_to_playlist, methods=["POST"]),
        Route("/api/playlists/{playlist_id}/songs/{song_id}", api_remove_song_from_playlist, methods=["DELETE"]),
        Route("/api/queue", get_queue, methods=["GET"]),
        Route("/api/queue/clear", clear_queue_finished, methods=["POST"]),
        Route("/api/queue/{job_id}", get_queue_job, methods=["GET"]),
        Route("/api/queue/{job_id}", cancel_queue_job, methods=["DELETE"]),
        Route("/api/queue/{job_id}/cancel", cancel_queue_job, methods=["POST"]),
        Route("/api/queue/{job_id}/retry", retry_queue_job, methods=["POST"]),
    ]
    app = Starlette(routes=routes)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


app = create_app()


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.2)
        return sock.connect_ex((host, port)) == 0


def start_api_server(host: str = DEFAULT_API_HOST, port: int = DEFAULT_API_PORT) -> tuple[str, int] | None:
    """Start the HTTP API server in a background daemon thread (used by Streamlit)."""
    if _port_in_use(host, port):
        return (host, port)
    import uvicorn

    cfg = uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(cfg)
    server.install_signal_handlers = lambda: None  # safe in a non-main thread
    thread = threading.Thread(target=server.run, daemon=True, name="vin-api-server")
    thread.start()
    return (host, port)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vin-Musicator HTTP API server")
    parser.add_argument("--host", default=DEFAULT_API_HOST, help=f"Bind host (default: {DEFAULT_API_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_API_PORT, help=f"Bind port (default: {DEFAULT_API_PORT})")
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
