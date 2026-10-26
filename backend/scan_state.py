"""Latest full-scan snapshot.

In-memory fast path PLUS a MongoDB-backed shared copy so every backend
process/replica serves the same published result (an in-memory-only snapshot
meant other replicas returned empty/stale data after a scan completed
elsewhere, and a restart wiped it).
"""

from db import db

LATEST: dict = {}


def set_latest(scan: dict) -> None:
    LATEST.clear()
    LATEST.update(scan)


def get_latest() -> dict:
    return LATEST


async def persist_latest(scan: dict) -> None:
    """Publish the snapshot to MongoDB so all processes serve it."""
    doc = dict(scan)
    doc["_id"] = "latest"
    await db.scan_state.replace_one({"_id": "latest"}, doc, upsert=True)


async def get_latest_async() -> dict:
    """Shared read: refresh memory from MongoDB (source of truth across
    processes); memory remains as a fallback if the DB read fails."""
    try:
        doc = await db.scan_state.find_one({"_id": "latest"})
        if doc:
            doc = dict(doc)
            doc.pop("_id", None)
            LATEST.clear()
            LATEST.update(doc)
    except Exception:
        pass
    return LATEST
