"""MongoDB-backed registry for background full-universe scan jobs.

Fresh Scan is asynchronous: POST /api/scan/run creates a job and returns
immediately; the heavy LIVE scan runs in the background; the app polls
GET /api/scan/job/{job_id} until a terminal state.

Job state lives in MongoDB (NOT in process memory) so it survives
load-balanced replicas and process restarts — an in-memory registry caused
the production "Scan job not found" failure when the poll request was routed
to a different process than the one that created the job. A unique partial
index on active_flag=1 enforces single-flight across ALL processes, so
concurrent taps never create duplicate scans / Groww request storms.
"""

import uuid
from datetime import datetime, timedelta, timezone

from pymongo.errors import DuplicateKeyError

from db import db

TERMINAL = {"COMPLETED", "FAILED", "DATA_FRESHNESS_FAILED"}
STALE_AFTER_MIN = 15  # a non-terminal job untouched this long was interrupted


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean(doc: dict | None) -> dict | None:
    if not doc:
        return None
    job = dict(doc)
    job.pop("_id", None)
    job.pop("active_flag", None)
    return job


async def ensure_indexes() -> None:
    await db.scan_jobs.create_index("job_id", unique=True)
    # single-flight across all processes: at most ONE active job
    await db.scan_jobs.create_index(
        "active_flag", unique=True, partialFilterExpression={"active_flag": 1}
    )


async def mark_interrupted() -> None:
    """On startup: jobs still QUEUED/RUNNING belong to a dead process."""
    await db.scan_jobs.update_many(
        {"active_flag": 1},
        {
            "$set": {
                "state": "FAILED",
                "error": "Scan interrupted (backend restarted).",
                "finished_at": _now(),
                "updated_at": _now(),
            },
            "$unset": {"active_flag": ""},
        },
    )


async def create_job() -> tuple[dict, bool]:
    """Return (job, created). If a scan is already in flight ANYWHERE, returns
    the existing job with created=False so no duplicate scan/Groww load starts."""
    existing = await db.scan_jobs.find_one({"active_flag": 1})
    if existing:
        return _clean(existing), False
    job = {
        "job_id": uuid.uuid4().hex[:12],
        "state": "QUEUED",
        "phase": "QUEUED",
        "progress": 0,
        "active_flag": 1,
        "started_at": _now(),
        "updated_at": _now(),
        "finished_at": None,
        "error": None,
        "result_created_at": None,
        "summary": None,
    }
    try:
        await db.scan_jobs.insert_one(job)
    except DuplicateKeyError:
        # another process won the race — reuse its job
        existing = await db.scan_jobs.find_one({"active_flag": 1})
        if existing:
            return _clean(existing), False
        raise
    return _clean(job), True


async def update(job_id: str, **kw) -> dict | None:
    sets = {**kw, "updated_at": _now()}
    op: dict = {"$set": sets}
    if kw.get("state") in TERMINAL:
        sets["finished_at"] = _now()
        op["$unset"] = {"active_flag": ""}
    await db.scan_jobs.update_one({"job_id": job_id}, op)
    return await get(job_id)


async def get(job_id: str) -> dict | None:
    job = _clean(await db.scan_jobs.find_one({"job_id": job_id}))
    if not job:
        return None
    # staleness: a non-terminal job with no recent updates was interrupted
    if job["state"] not in TERMINAL:
        try:
            last = datetime.fromisoformat(job.get("updated_at") or job["started_at"])
            if datetime.now(timezone.utc) - last > timedelta(minutes=STALE_AFTER_MIN):
                return await update(job_id, state="FAILED",
                                    error="Scan interrupted (no progress — backend restarted).")
        except (TypeError, ValueError):
            pass
    return job
