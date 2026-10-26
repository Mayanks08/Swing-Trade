"""Database layer supporting Supabase (PostgREST) + local SQLite persistence.

Provides an async Motor-compatible `db` interface (`db.<collection>.find_one`,
`insert_one`, `update_one`, `update_many`, `replace_one`, `delete_one`,
`delete_many`, `find`, `distinct`, `create_index`, and `db.command("ping")`)
plus synchronous `get_sync_collection(name)` for `provider._token_store()`.

Storage modes:
1. When `SUPABASE_URL` and `SUPABASE_KEY` (or `SUPABASE_SERVICE_ROLE_KEY`) are
   configured in `.env`, documents are synced with Supabase table
   `swing_os_documents (collection text, doc_id text, data jsonb, updated_at timestamptz, primary key (collection, doc_id))`
   and mirrored locally in SQLite for fast queries.
2. When Supabase credentials are not yet configured, it runs seamlessly on the
   embedded SQLite store (`swing_os_local.db`) with zero external dependencies.
"""

import copy
import json
import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from bson import ObjectId
from dotenv import load_dotenv
from pymongo.errors import DuplicateKeyError

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / ".env")

logger = logging.getLogger("swing-os.db")

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = (
    os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    or os.environ.get("SUPABASE_KEY", "").strip()
    or os.environ.get("SUPABASE_ANON_KEY", "").strip()
)
SUPABASE_TABLE = os.environ.get("SUPABASE_TABLE", "swing_os_documents").strip()
SQLITE_PATH = ROOT_DIR / os.environ.get("LOCAL_DB_FILE", "swing_os_local.db")


def _encode_val(v: Any) -> Any:
    if isinstance(v, ObjectId):
        return {"$oid": str(v)}
    if isinstance(v, datetime):
        if v.tzinfo is None:
            v = v.replace(tzinfo=timezone.utc)
        return {"$date": v.isoformat()}
    if isinstance(v, dict):
        return {k: _encode_val(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_encode_val(x) for x in v]
    return v


def _decode_val(v: Any) -> Any:
    if isinstance(v, dict):
        if len(v) == 1 and "$oid" in v:
            try:
                return ObjectId(v["$oid"])
            except Exception:
                return v["$oid"]
        if len(v) == 1 and "$date" in v:
            dt = datetime.fromisoformat(v["$date"])
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        return {k: _decode_val(val) for k, val in v.items()}
    if isinstance(v, list):
        return [_decode_val(x) for x in v]
    return v


def _doc_key(doc_id: Any) -> str:
    return f"oid:{doc_id}" if isinstance(doc_id, ObjectId) else f"str:{doc_id}"


def _matches(doc: dict, filt: dict | None) -> bool:
    if not filt:
        return True
    for k, cond in filt.items():
        if k == "$or":
            if not any(_matches(doc, sub) for sub in cond):
                return False
            continue
        val = doc.get(k)
        if isinstance(cond, dict) and any(op.startswith("$") for op in cond):
            for op, target in cond.items():
                if op == "$in":
                    if val not in target:
                        return False
                elif op == "$ne":
                    if val == target:
                        return False
                elif op == "$gte":
                    if val is None or val < target:
                        return False
                elif op == "$lte":
                    if val is None or val > target:
                        return False
                elif op == "$gt":
                    if val is None or val <= target:
                        return False
                elif op == "$lt":
                    if val is None or val >= target:
                        return False
        else:
            if val != cond:
                return False
    return True


class _InsertOneResult:
    def __init__(self, inserted_id: Any):
        self.inserted_id = inserted_id


class _StoreEngine:
    def __init__(self):
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(SQLITE_PATH), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                collection TEXT NOT NULL,
                doc_key TEXT NOT NULL,
                data TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (collection, doc_key)
            )
            """
        )
        self._conn.commit()
        self._unique_indexes: dict[str, list[tuple[str, dict | None]]] = {}
        self._supabase_synced: set[str] = set()

    @property
    def supabase_enabled(self) -> bool:
        return bool(SUPABASE_URL and SUPABASE_KEY)

    def _sb_headers(self) -> dict[str, str]:
        return {
            "apikey": SUPABASE_KEY,
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "Content-Type": "application/json",
            "Prefer": "resolution=merge-duplicates",
        }

    def _sync_from_supabase(self, collection: str) -> None:
        if not self.supabase_enabled or collection in self._supabase_synced:
            return
        self._supabase_synced.add(collection)
        try:
            r = requests.get(
                f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}",
                params={"collection": f"eq.{collection}", "select": "doc_id,data,updated_at"},
                headers=self._sb_headers(),
                timeout=8,
            )
            if r.status_code == 200:
                rows = r.json()
                with self._lock:
                    for row in rows:
                        raw_data = row.get("data")
                        if isinstance(raw_data, dict):
                            raw_str = json.dumps(raw_data)
                        else:
                            raw_str = str(raw_data)
                        self._conn.execute(
                            "INSERT OR REPLACE INTO documents (collection, doc_key, data, updated_at) VALUES (?, ?, ?, ?)",
                            (collection, row["doc_id"], raw_str, row.get("updated_at") or datetime.now(timezone.utc).isoformat()),
                        )
                    self._conn.commit()
        except Exception as e:
            logger.debug("Supabase initial sync skipped for %s: %s", collection, e)

    def _push_to_supabase(self, collection: str, doc_key: str, encoded_doc: dict) -> None:
        if not self.supabase_enabled:
            return
        try:
            requests.post(
                f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}",
                headers=self._sb_headers(),
                json={
                    "collection": collection,
                    "doc_id": doc_key,
                    "data": encoded_doc,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
                timeout=6,
            )
        except Exception as e:
            logger.debug("Supabase upsert non-fatal warning: %s", e)

    def _delete_from_supabase(self, collection: str, doc_key: str) -> None:
        if not self.supabase_enabled:
            return
        try:
            requests.delete(
                f"{SUPABASE_URL}/rest/v1/{SUPABASE_TABLE}",
                params={"collection": f"eq.{collection}", "doc_id": f"eq.{doc_key}"},
                headers=self._sb_headers(),
                timeout=6,
            )
        except Exception as e:
            logger.debug("Supabase delete non-fatal warning: %s", e)

    def add_unique_index(self, collection: str, field: str, partial: dict | None = None) -> None:
        with self._lock:
            lst = self._unique_indexes.setdefault(collection, [])
            if (field, partial) not in lst:
                lst.append((field, partial))

    def all_docs(self, collection: str) -> list[tuple[str, dict]]:
        self._sync_from_supabase(collection)
        with self._lock:
            cur = self._conn.execute("SELECT doc_key, data FROM documents WHERE collection = ?", (collection,))
            return [(rk, _decode_val(json.loads(raw))) for rk, raw in cur.fetchall()]

    def _check_unique(self, collection: str, candidate: dict, exclude_key: str | None = None) -> None:
        indexes = self._unique_indexes.get(collection, [])
        if not indexes:
            return
        existing = self.all_docs(collection)
        for field, partial in indexes:
            if partial and not _matches(candidate, partial):
                continue
            val = candidate.get(field)
            if val is None:
                continue
            for rk, doc in existing:
                if rk == exclude_key:
                    continue
                if partial and not _matches(doc, partial):
                    continue
                if doc.get(field) == val:
                    raise DuplicateKeyError(f"Duplicate key error on {collection}.{field}={val!r}")

    def save_doc(self, collection: str, doc: dict, is_new: bool = False) -> Any:
        with self._lock:
            doc = copy.deepcopy(doc)
            if "_id" not in doc or doc["_id"] is None:
                doc["_id"] = ObjectId()
            rk = _doc_key(doc["_id"])
            if is_new:
                cur = self._conn.execute(
                    "SELECT 1 FROM documents WHERE collection = ? AND doc_key = ?", (collection, rk)
                )
                if cur.fetchone():
                    raise DuplicateKeyError(f"Duplicate _id {doc['_id']!r} in {collection}")
            self._check_unique(collection, doc, exclude_key=None if is_new else rk)
            encoded = _encode_val(doc)
            now = datetime.now(timezone.utc).isoformat()
            self._conn.execute(
                "INSERT OR REPLACE INTO documents (collection, doc_key, data, updated_at) VALUES (?, ?, ?, ?)",
                (collection, rk, json.dumps(encoded), now),
            )
            self._conn.commit()
        self._push_to_supabase(collection, rk, encoded)
        return doc["_id"]

    def remove_key(self, collection: str, rk: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM documents WHERE collection = ? AND doc_key = ?", (collection, rk))
            self._conn.commit()
        self._delete_from_supabase(collection, rk)


_ENGINE = _StoreEngine()


class _AsyncCursor:
    def __init__(self, docs: list[dict], projection: dict | None = None):
        self._docs = docs
        self._projection = projection
        self._idx = 0

    def sort(self, key_or_list: str | list, direction: int = 1) -> "_AsyncCursor":
        if isinstance(key_or_list, list):
            for k, d in reversed(key_or_list):
                self._docs.sort(key=lambda x: (x.get(k) is None, x.get(k)), reverse=(d < 0))
        else:
            self._docs.sort(
                key=lambda x: (x.get(key_or_list) is None, x.get(key_or_list)),
                reverse=(direction < 0),
            )
        return self

    def limit(self, n: int) -> "_AsyncCursor":
        self._docs = self._docs[:n]
        return self

    def __aiter__(self):
        self._idx = 0
        return self

    async def __anext__(self) -> dict:
        if self._idx >= len(self._docs):
            raise StopAsyncIteration
        doc = copy.deepcopy(self._docs[self._idx])
        self._idx += 1
        if self._projection:
            inc = [k for k, v in self._projection.items() if v]
            if inc:
                keep = set(inc) | {"_id"}
                doc = {k: v for k, v in doc.items() if k in keep}
        return doc


class _Collection:
    def __init__(self, name: str):
        self.name = name

    async def create_index(self, key: str, unique: bool = False, partialFilterExpression: dict | None = None, **kw):
        if unique:
            _ENGINE.add_unique_index(self.name, key, partialFilterExpression)
        return key

    async def find_one(self, filt: dict | None = None, sort: list | None = None) -> dict | None:
        docs = [doc for _, doc in _ENGINE.all_docs(self.name) if _matches(doc, filt)]
        if not docs:
            return None
        if sort:
            for k, d in reversed(sort):
                docs.sort(key=lambda x: (x.get(k) is None, x.get(k)), reverse=(d < 0))
        return copy.deepcopy(docs[0])

    def find(self, filt: dict | None = None, projection: dict | None = None) -> _AsyncCursor:
        docs = [doc for _, doc in _ENGINE.all_docs(self.name) if _matches(doc, filt)]
        return _AsyncCursor(docs, projection)

    async def insert_one(self, doc: dict) -> _InsertOneResult:
        ins_id = _ENGINE.save_doc(self.name, doc, is_new=True)
        doc["_id"] = ins_id
        return _InsertOneResult(ins_id)

    async def update_one(self, filt: dict, update: dict, upsert: bool = False) -> None:
        for _, doc in _ENGINE.all_docs(self.name):
            if _matches(doc, filt):
                self._apply_update(doc, update, is_insert=False)
                _ENGINE.save_doc(self.name, doc, is_new=False)
                return
        if upsert:
            base = {k: v for k, v in filt.items() if not k.startswith("$") and not isinstance(v, dict)}
            self._apply_update(base, update, is_insert=True)
            _ENGINE.save_doc(self.name, base, is_new=True)

    async def update_many(self, filt: dict, update: dict) -> None:
        for _, doc in _ENGINE.all_docs(self.name):
            if _matches(doc, filt):
                self._apply_update(doc, update, is_insert=False)
                _ENGINE.save_doc(self.name, doc, is_new=False)

    async def replace_one(self, filt: dict, replacement: dict, upsert: bool = False) -> None:
        for _, doc in _ENGINE.all_docs(self.name):
            if _matches(doc, filt):
                new_doc = copy.deepcopy(replacement)
                new_doc["_id"] = doc["_id"]
                _ENGINE.save_doc(self.name, new_doc, is_new=False)
                return
        if upsert:
            new_doc = copy.deepcopy(replacement)
            if "_id" not in new_doc and "_id" in filt:
                new_doc["_id"] = filt["_id"]
            _ENGINE.save_doc(self.name, new_doc, is_new=True)

    async def delete_one(self, filt: dict) -> None:
        for rk, doc in _ENGINE.all_docs(self.name):
            if _matches(doc, filt):
                _ENGINE.remove_key(self.name, rk)
                return

    async def delete_many(self, filt: dict) -> None:
        for rk, doc in _ENGINE.all_docs(self.name):
            if _matches(doc, filt):
                _ENGINE.remove_key(self.name, rk)

    async def distinct(self, field: str, filt: dict | None = None) -> list:
        out = []
        for _, doc in _ENGINE.all_docs(self.name):
            if _matches(doc, filt):
                val = doc.get(field)
                if val is not None and val not in out:
                    out.append(val)
        return out

    @staticmethod
    def _apply_update(doc: dict, update: dict, is_insert: bool) -> None:
        if "$set" in update:
            doc.update(copy.deepcopy(update["$set"]))
        if is_insert and "$setOnInsert" in update:
            for k, v in update["$setOnInsert"].items():
                doc.setdefault(k, copy.deepcopy(v))
        if "$unset" in update:
            for k in update["$unset"]:
                doc.pop(k, None)


class _SyncCollection:
    """Synchronous collection adapter used by provider._token_store()."""

    def __init__(self, name: str):
        self.name = name

    def find_one(self, filt: dict) -> dict | None:
        for _, doc in _ENGINE.all_docs(self.name):
            if _matches(doc, filt):
                return copy.deepcopy(doc)
        return None

    def replace_one(self, filt: dict, doc: dict, upsert: bool = False) -> None:
        for _, existing in _ENGINE.all_docs(self.name):
            if _matches(existing, filt):
                new_doc = copy.deepcopy(doc)
                new_doc["_id"] = existing["_id"]
                _ENGINE.save_doc(self.name, new_doc, is_new=False)
                return
        if upsert:
            new_doc = copy.deepcopy(doc)
            if "_id" not in new_doc and "_id" in filt:
                new_doc["_id"] = filt["_id"]
            _ENGINE.save_doc(self.name, new_doc, is_new=True)

    def delete_one(self, filt: dict) -> None:
        for rk, existing in _ENGINE.all_docs(self.name):
            if _matches(existing, filt):
                _ENGINE.remove_key(self.name, rk)
                return


def get_sync_collection(name: str) -> _SyncCollection:
    return _SyncCollection(name)


class _Database:
    def __init__(self):
        self._cols: dict[str, _Collection] = {}

    def __getattr__(self, name: str) -> _Collection:
        if name not in self._cols:
            self._cols[name] = _Collection(name)
        return self._cols[name]

    def __getitem__(self, name: str) -> _Collection:
        return getattr(self, name)

    async def command(self, cmd: str) -> dict:
        if _ENGINE.supabase_enabled:
            r = requests.get(
                f"{SUPABASE_URL}/rest/v1/",
                headers=_ENGINE._sb_headers(),
                timeout=5,
            )
            if r.status_code >= 500:
                raise RuntimeError(f"Supabase ping HTTP {r.status_code}")
        return {"ok": 1, "backend": "supabase" if _ENGINE.supabase_enabled else "sqlite-local"}


class _Client:
    def close(self) -> None:
        pass


client = _Client()
db = _Database()
