"""
The local mirror engine: SPARQL over the pyoxigraph store in data/mirror (read-only).

Default graph = EMPTY on purpose. All data lives in named graphs (one per cuboid), and the union
view multiplies joins (every dump repeats the shared members). So a query that forgets
GRAPH <cuboid> { ... } returns nothing instead of a silently inflated number.

Timeouts: pyoxigraph has no query timeout, but it releases the GIL while it works (measured:
another thread kept ticking every 0.2 s during a 2 s query), so the query runs in a worker
thread and the caller stops waiting after `timeout` seconds. The worker cannot be killed; it
finishes in the background and its answer is dropped. The pool is small so runaway queries
cannot pile up without limit.
"""
from __future__ import annotations

import concurrent.futures as cf
import time
from pathlib import Path

import pyoxigraph as ox

from .core import QueryError, QueryTimeout, RawResult, StoreError, Term, check_read_only


QUALITY_STAMP = "quality_stamp.txt"          # written by mirror/audit.py after it rewrites the quality graph


def _term(t) -> Term | None:
    if t is None:
        return None
    if isinstance(t, ox.Literal):
        return Term("literal", t.value, t.datatype.value if t.datatype else None, t.language)
    if isinstance(t, ox.BlankNode):
        return Term("bnode", t.value)
    return Term("uri", t.value)


class LocalEngine:
    source = "mirror"

    def __init__(self, path: str | Path, timeout: float = 120, max_rows: int = 500_000, workers: int = 2):
        self.path = Path(path)
        if not (self.path / "CURRENT").exists():
            raise StoreError(f"no mirror at {self.path}: run python -m mirror.build")
        self.store = ox.Store.read_only(str(self.path))
        self.timeout, self.max_rows = timeout, max_rows
        self._pool = cf.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sparql")

    @property
    def backend_id(self) -> str:
        """Changes when the mirror is rebuilt or re-audited (the quality graph changes what queries return), so
        cached answers of an old mirror are not reused."""
        stamps = []
        for name in ("load_stats.json", QUALITY_STAMP):
            f = self.path / name
            stamps.append(str(f.stat().st_mtime_ns if f.exists() else 0))
        return f"mirror:{self.path.resolve()}:{':'.join(stamps)}"

    def _run(self, query: str) -> RawResult:
        try:
            res = self.store.query(query)
        except SyntaxError as e:
            raise QueryError(f"SPARQL syntax: {e}") from e
        except (OSError, ValueError, RuntimeError) as e:
            raise QueryError(f"{e.__class__.__name__}: {e}") from e
        if isinstance(res, (bool, ox.QueryBoolean)):                  # ASK
            return RawResult(["ask"], [[Term("literal", str(bool(res)).lower(),
                                             "http://www.w3.org/2001/XMLSchema#boolean")]])
        if not isinstance(res, ox.QuerySolutions):
            del res
            raise QueryError("only SELECT and ASK queries are supported")
        names = [v.value for v in res.variables]
        rows, too_many, sol = [], False, None
        for sol in res:
            rows.append([_term(sol[i]) for i in range(len(names))])
            if len(rows) > self.max_rows:
                too_many = True
                break
        # The result cursor may only be freed on the thread that made it: drop it HERE, before an
        # exception's traceback could carry it to the caller's thread.
        del sol, res
        if too_many:
            raise QueryError(f"more than {self.max_rows:,} rows: aggregate or add LIMIT")
        return RawResult(names, rows)

    def run(self, query: str, timeout: float | None = None) -> tuple[RawResult, float]:
        check_read_only(query)
        t0 = time.perf_counter()
        fut = self._pool.submit(self._run, query)
        try:
            raw = fut.result(timeout=timeout or self.timeout)
        except cf.TimeoutError:
            fut.cancel()
            raise QueryTimeout(f"query ran longer than {timeout or self.timeout:g} s") from None
        return raw, time.perf_counter() - t0
