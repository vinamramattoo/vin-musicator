"""Background worker: runs queued song creations and Studio upgrades one at a time.

Started on demand by the app (``python -m studio.worker``) in its own process,
so the UI never blocks and the models' memory is fully returned to the system
when the queue is empty. Only one worker runs at a time (``library/.worker.lock``).
"""
from __future__ import annotations

import time
import traceback

from . import config  # noqa: F401  (sets cache/env paths before model imports)
from . import jobs
from .library import add_song, get_song, update_song

IDLE_EXIT_SECONDS = 20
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
            jobs.finish(job["id"], "done", song_id=song["id"])
        elif job["kind"] == "upgrade":
            song = get_song(job.get("song_id") or "")
            if not song:
                jobs.finish(job["id"], "failed", error="This song was deleted before its upgrade started.")
                return
            res = engine.render_song(song["output_dir"], on_stage=on_stage, **params)
            update_song(song["id"], ode_steps=res["ode_steps"])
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
