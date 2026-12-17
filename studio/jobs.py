"""Persistent generation queue shared by the Streamlit app and the background worker.

Jobs live in ``library/jobs.json``; every change happens under an exclusive file
lock so the app (enqueue, reorder, cancel) and the worker (claim, progress,
finish) never overwrite each other. Queued jobs run in list order.

Job fields: id, kind ("create" | "upgrade" | "lyrics"), title, style, song_id, params,
status ("queued" | "running" | "cancelling" | "done" | "failed" | "cancelled"),
progress (0..1), message, estimate_seconds, created_at, started_at,
finished_at, error, result_song_id.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from .config import LIBRARY_DIR, PROJECT_DIR, ensure_dirs

try:  # POSIX
    import fcntl

    def _lock(fh, blocking: bool = True) -> bool:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            return True
        except BlockingIOError:
            return False

    def _unlock(fh) -> None:
        fcntl.flock(fh, fcntl.LOCK_UN)

except ImportError:  # Windows
    import msvcrt

    def _lock(fh, blocking: bool = True) -> bool:
        while True:
            try:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                return True
            except OSError:
                if not blocking:
                    return False
                time.sleep(0.05)

    def _unlock(fh) -> None:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


JOBS_FILE = LIBRARY_DIR / "jobs.json"
JOBS_LOCK = LIBRARY_DIR / ".jobs.lock"
WORKER_LOCK = LIBRARY_DIR / ".worker.lock"
WORKER_LOG = LIBRARY_DIR / "worker.log"

ACTIVE = ("running", "cancelling")
FINISHED = ("done", "failed", "cancelled")
HISTORY_LIMIT = 30

# Fallback whole-song estimates (seconds) for a ~3:45 song on a 16 GB M4 MacBook Air.
_DEFAULT_CREATE_SECONDS = {32: 22 * 60, 8: 8 * 60}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _read() -> list[dict[str, Any]]:
    try:
        data = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _write(jobs: list[dict[str, Any]]) -> None:
    tmp = JOBS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(jobs, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, JOBS_FILE)


@contextmanager
def _locked() -> Iterator[list[dict[str, Any]]]:
    """Yields the job list under an exclusive lock and saves it afterwards."""
    ensure_dirs()
    with open(JOBS_LOCK, "a+") as fh:
        _lock(fh)
        try:
            jobs = _read()
            yield jobs
            _write(jobs)
        finally:
            _unlock(fh)


def list_jobs() -> list[dict[str, Any]]:
    return _read()


def _find(jobs: list[dict[str, Any]], job_id: str) -> dict[str, Any] | None:
    return next((j for j in jobs if j.get("id") == job_id), None)


# ── Estimates ────────────────────────────────────────────────────────────────

def estimate_create_seconds(ode_steps: int, history: list[dict[str, Any]] | None = None) -> float:
    """Typical time for a new song at ``ode_steps``, from this machine's past runs if any."""
    history = _read() if history is None else history
    took = [
        j["took_seconds"]
        for j in history
        if j.get("kind") == "create" and j.get("status") == "done"
        and j.get("params", {}).get("ode_steps") == ode_steps and j.get("took_seconds")
    ]
    if took:
        took = sorted(took[-5:])
        return float(took[len(took) // 2])
    return float(_DEFAULT_CREATE_SECONDS.get(ode_steps, 22 * 60 * ode_steps / 32))


def remaining_seconds(job: dict[str, Any], history: list[dict[str, Any]] | None = None) -> float:
    est = float(job.get("estimate_seconds") or 0)
    if job.get("kind") == "create" and history is not None:
        # Re-estimate from songs this machine has finished since the job was queued.
        est = estimate_create_seconds(int(job.get("params", {}).get("ode_steps", 32)), history)
    if job.get("status") in ACTIVE and job.get("started_at_ts"):
        return max(est - (time.time() - job["started_at_ts"]), 0.0)
    return est


# ── App side ─────────────────────────────────────────────────────────────────

def enqueue(kind: str, *, title: str, style: str = "", params: dict[str, Any], song_id: str | None = None,
            playlist_id: str | None = None, estimate_seconds: float = 0.0, front: bool = False) -> tuple[dict[str, Any], int]:
    """Adds a job to the end of the queue (or ahead of every waiting job with
    ``front``); returns it and its 1-based place in line."""
    job = {
        "id": uuid.uuid4().hex[:8],
        "kind": kind,
        "title": title.strip() or "Untitled Track",
        "style": style,
        "song_id": song_id,
        "playlist_id": playlist_id,
        "params": params,
        "status": "queued",
        "progress": 0.0,
        "message": "Waiting",
        "estimate_seconds": round(float(estimate_seconds), 1),
        "created_at": _now(),
    }
    with _locked() as jobs:
        first_waiting = next((i for i, j in enumerate(jobs) if j.get("status") == "queued"), len(jobs))
        jobs.insert(first_waiting if front else len(jobs), job)
        position = sum(1 for j in jobs[: jobs.index(job) + 1] if j.get("status") in ("queued",) + ACTIVE)
    ensure_worker()
    return job, position


def active_song_jobs(kind: str, jobs: list[dict[str, Any]] | None = None) -> dict[str, str]:
    """song_id -> status for waiting or running jobs of ``kind``."""
    jobs = _read() if jobs is None else jobs
    return {
        j["song_id"]: j["status"] for j in jobs
        if j.get("kind") == kind and j.get("song_id") and j.get("status") in ("queued",) + ACTIVE
    }


def active_upgrade_ids(jobs: list[dict[str, Any]] | None = None) -> set[str]:
    jobs = _read() if jobs is None else jobs
    return {
        j["song_id"] for j in jobs
        if j.get("kind") == "upgrade" and j.get("song_id") and j.get("status") in ("queued",) + ACTIVE
    }


def move(job_id: str, delta: int) -> None:
    """Moves a waiting job ``delta`` places (negative = earlier); ``delta=-999`` sends it to the front."""
    with _locked() as jobs:
        waiting = [i for i, j in enumerate(jobs) if j.get("status") == "queued"]
        pos = next((k for k, i in enumerate(waiting) if jobs[i]["id"] == job_id), None)
        if pos is None:
            return
        target = min(max(pos + delta, 0), len(waiting) - 1)
        if target == pos:
            return
        order = [jobs[i] for i in waiting]
        order.insert(target, order.pop(pos))
        for slot, job in zip(waiting, order):
            jobs[slot] = job


def cancel(job_id: str) -> None:
    with _locked() as jobs:
        job = _find(jobs, job_id)
        if not job:
            return
        if job["status"] == "queued":
            job.update(status="cancelled", finished_at=_now(), message="Cancelled")
        elif job["status"] == "running":
            job.update(status="cancelling", message="Stopping after the current step…")


def cancel_all_waiting() -> None:
    with _locked() as jobs:
        for job in jobs:
            if job.get("status") == "queued":
                job.update(status="cancelled", finished_at=_now(), message="Cancelled")


def retry(job_id: str) -> dict[str, Any] | None:
    with _locked() as jobs:
        old = _find(jobs, job_id)
        if not old:
            return None
        jobs.remove(old)
        new = {k: old[k] for k in ("kind", "title", "style", "song_id", "playlist_id", "params", "estimate_seconds") if k in old}
        new.update(id=uuid.uuid4().hex[:8], status="queued", progress=0.0, message="Waiting", created_at=_now())
        jobs.append(new)
    ensure_worker()
    return new


def clear_finished() -> None:
    with _locked() as jobs:
        jobs[:] = [j for j in jobs if j.get("status") not in FINISHED]


# ── Worker side ──────────────────────────────────────────────────────────────

def claim_next() -> dict[str, Any] | None:
    with _locked() as jobs:
        job = next((j for j in jobs if j.get("status") == "queued"), None)
        if job:
            job.update(status="running", started_at=_now(), started_at_ts=time.time(),
                       progress=0.0, message="Starting…")
        return dict(job) if job else None


def report(job_id: str, progress: float, message: str) -> str:
    """Saves progress; returns the job's status so the worker can notice a cancel."""
    with _locked() as jobs:
        job = _find(jobs, job_id)
        if not job:
            return "cancelling"
        if job["status"] == "running":
            job.update(progress=round(min(max(progress, 0.0), 1.0), 4), message=message)
        return job["status"]


def finish(job_id: str, status: str, *, error: str | None = None, song_id: str | None = None) -> None:
    with _locked() as jobs:
        job = _find(jobs, job_id)
        if not job:
            return
        took = time.time() - job.get("started_at_ts", time.time())
        job.update(status=status, finished_at=_now(), took_seconds=round(took, 1),
                   progress=1.0 if status == "done" else job.get("progress", 0.0),
                   message={"done": "Done", "failed": "Failed", "cancelled": "Cancelled"}[status])
        if error:
            job["error"] = error
        if song_id:
            job["result_song_id"] = song_id
        finished = [j for j in jobs if j.get("status") in FINISHED]
        for old in finished[:-HISTORY_LIMIT]:
            jobs.remove(old)


def mark_orphans() -> None:
    """Jobs left running by a worker that died are marked failed (or cancelled)."""
    with _locked() as jobs:
        for job in jobs:
            if job.get("status") == "running":
                job.update(status="failed", finished_at=_now(), message="Failed",
                           error="The background worker stopped unexpectedly. Press Retry to run it again.")
            elif job.get("status") == "cancelling":
                job.update(status="cancelled", finished_at=_now(), message="Cancelled")


# ── Worker process management ────────────────────────────────────────────────

def worker_alive() -> bool:
    ensure_dirs()
    with open(WORKER_LOCK, "a+") as fh:
        if _lock(fh, blocking=False):
            _unlock(fh)
            return False
        return True


def ensure_worker() -> bool:
    """Starts the background worker if jobs are waiting and none is running.

    Also cleans up jobs a crashed worker left behind. Returns True if a
    worker is (now) running.
    """
    if worker_alive():
        return True
    jobs = _read()
    if any(j.get("status") in ACTIVE for j in jobs):
        mark_orphans()
        jobs = _read()
    if not any(j.get("status") == "queued" for j in jobs):
        return False
    log = open(WORKER_LOG, "a", encoding="utf-8")
    kwargs: dict[str, Any] = {"cwd": str(PROJECT_DIR), "stdout": log, "stderr": subprocess.STDOUT,
                              "stdin": subprocess.DEVNULL}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0)
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen([sys.executable, "-m", "studio.worker"], **kwargs)
    log.close()
    return True


def hold_worker_lock(timeout: float = 15.0):
    """Called by the worker: returns the open lock file, or None if another worker holds it."""
    ensure_dirs()
    fh = open(WORKER_LOCK, "a+")
    deadline = time.time() + timeout
    while time.time() < deadline:
        if _lock(fh, blocking=False):
            return fh
        time.sleep(0.25)
    fh.close()
    return None


ProgressFn = Callable[[str, float], None]
