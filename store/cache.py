"""
Result cache in front of any engine: SQLite on disk, key = sha256(backend id + normalised query).

What is stored is the RAW result (terms with datatypes), not the DataFrame, so a cached answer
goes through exactly the same typing as a fresh one. The data is static (CovKG ends 2022-12-31),
so entries never expire by age; they are invalidated when the backend id changes, i.e. when the
mirror is rebuilt (its load_stats.json gets a new modification time).

Why SQLite: one file, in the standard library, safe for the API and the UI to share.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .core import RawResult, Term, query_key

SCHEMA = """CREATE TABLE IF NOT EXISTS results (
    key TEXT PRIMARY KEY, backend TEXT, query TEXT, payload TEXT,
    backend_seconds REAL, rows INTEGER, created REAL, hits INTEGER DEFAULT 0)"""


def _dump(raw: RawResult) -> str:
    return json.dumps({"v": raw.variables,
                       "r": [[None if t is None else [t.kind, t.value, t.datatype, t.lang] for t in row]
                             for row in raw.rows]}, ensure_ascii=False, separators=(",", ":"))


def _load(payload: str) -> RawResult:
    js = json.loads(payload)
    return RawResult(js["v"], [[None if t is None else Term(*t) for t in row] for row in js["r"]])


class ResultCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(SCHEMA)
        self._db.commit()

    def get(self, query: str, backend_id: str) -> tuple[RawResult, float] | None:
        k = query_key(query, backend_id)
        with self._lock:
            row = self._db.execute("SELECT payload, backend_seconds FROM results WHERE key = ?", (k,)).fetchone()
            if row is None:
                return None
            self._db.execute("UPDATE results SET hits = hits + 1 WHERE key = ?", (k,))
            self._db.commit()
        return _load(row[0]), row[1]

    def put(self, query: str, backend_id: str, raw: RawResult, seconds: float) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO results (key, backend, query, payload, backend_seconds, rows, "
                             "created, hits) VALUES (?, ?, ?, ?, ?, ?, ?, 0)",
                             (query_key(query, backend_id), backend_id, query, _dump(raw), seconds,
                              len(raw.rows), time.time()))
            self._db.commit()

    def stats(self) -> dict:
        with self._lock:
            n, hits, saved = self._db.execute(
                "SELECT COUNT(*), COALESCE(SUM(hits), 0), COALESCE(SUM(hits * backend_seconds), 0) FROM results").fetchone()
        return {"entries": n, "hits": hits, "seconds_saved": round(saved, 1)}

    def clear(self) -> None:
        with self._lock:
            self._db.execute("DELETE FROM results")
            self._db.commit()

    def close(self) -> None:
        self._db.close()
