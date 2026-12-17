"""Background worker: runs queued song creations, Studio upgrades and lyric syncs one at a time.

Started on demand by the app (``python -m studio.worker``) in its own process,
so the UI never blocks and the models' memory is fully returned to the system
when the queue is empty. Only one worker runs at a time (``library/.worker.lock``).
"""
from __future__ import annotations

import time
import traceback

from . import config  # noqa: F401  (sets cache/env paths before model imports)
from . import jobs
from .library import add_song, add_song_to_playlist, get_song, update_song

IDLE_EXIT_SECONDS = 20
LYRICS_SYNC_SECONDS = 45.0
REPORT_EVERY_SECONDS = 1.0


class JobCancelled(Exception):
    pass


def _progress_reporter(job_id: str):
    state = {"t": 0.0}

    def on_stage(message: str, fraction: float) -> None:
        now = time.monotonic()
        if now - state["t"] < REPORT_EVERY_SECONDS:
            return
        state["t"] = now
        if jobs.report(job_id, fraction, message) != "running":
            raise JobCancelled()

    return on_stage


def _queue_lyrics_sync(song: dict) -> None:
    """Times the new song's lyrics next, ahead of other waiting tasks (it takes under a minute)."""
    try:
        from .lyrics_align import can_sync

        if can_sync(song):
            jobs.enqueue("lyrics", title=song.get("title", ""), style=song.get("style", ""), params={},
                         song_id=song["id"], estimate_seconds=LYRICS_SYNC_SECONDS, front=True)
    except Exception:
        traceback.print_exc()  # a missing sync never fails the song


def run_job(engine, job: dict) -> None:
    params = dict(job.get("params") or {})
    on_stage = _progress_reporter(job["id"])
    print(f"[worker] start {job['id']} {job['kind']} '{job['title']}'", flush=True)
    try:
        if job["kind"] == "create":
            res = engine.generate_song(**params, on_stage=on_stage)
            song = add_song(
                title=params.get("title", ""),
                style=params.get("style", ""),
                lyrics=params.get("lyrics", ""),
                cot=params.get("cot", "full"),
                seed=res["seed"],
                audio_path=res["audio_path"],
                output_dir=res["output_dir"],
                duration_seconds=res["duration_seconds"],
                ode_steps=int(params.get("ode_steps", 32)),
            )
            if job.get("playlist_id"):
                add_song_to_playlist(job["playlist_id"], song["id"])
            jobs.finish(job["id"], "done", song_id=song["id"])
            _queue_lyrics_sync(song)
        elif job["kind"] == "upgrade":
            song = get_song(job.get("song_id") or "")
            if not song:
                jobs.finish(job["id"], "failed", error="This song was deleted before its upgrade started.")
                return
            res = engine.render_song(song["output_dir"], on_stage=on_stage, **params)
            update_song(song["id"], ode_steps=res["ode_steps"])
            if job.get("playlist_id"):
                add_song_to_playlist(job["playlist_id"], song["id"])
            jobs.finish(job["id"], "done", song_id=song["id"])
        elif job["kind"] == "lyrics":
            song = get_song(job.get("song_id") or "")
            if not song:
                jobs.finish(job["id"], "failed", error="This song was deleted before its lyrics were synced.")
                return
            from .lyrics_align import sync_song, unload_model

            try:
                sync_song(song, on_stage=on_stage)
            finally:
                unload_model()
            if job.get("playlist_id"):
                add_song_to_playlist(job["playlist_id"], song["id"])
            jobs.finish(job["id"], "done", song_id=song["id"])
        else:
            jobs.finish(job["id"], "failed", error=f"Unknown task type: {job['kind']}")
        print(f"[worker] done {job['id']}", flush=True)
    except JobCancelled:
        engine.unload()
        jobs.finish(job["id"], "cancelled")
        print(f"[worker] cancelled {job['id']}", flush=True)
    except Exception as exc:  # keep the worker alive for the next job
        traceback.print_exc()
        engine.unload()
        jobs.finish(job["id"], "failed", error=str(exc) or exc.__class__.__name__)


def main() -> None:
    lock = jobs.hold_worker_lock()
    if lock is None:
        return  # another worker is already running the queue
    jobs.mark_orphans()
    from .engine import StudioEngine

    engine = StudioEngine()
    idle_since = time.monotonic()
    try:
        while True:
            job = jobs.claim_next()
            if job is None:
                if time.monotonic() - idle_since > IDLE_EXIT_SECONDS:
                    break
                time.sleep(1.0)
                continue
            run_job(engine, job)
            idle_since = time.monotonic()
    finally:
        engine.unload()
        lock.close()
        print("[worker] queue empty, exiting", flush=True)


if __name__ == "__main__":
    main()
