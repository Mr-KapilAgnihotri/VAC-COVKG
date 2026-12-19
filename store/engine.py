"""
The one door to the data: Store.select(query) -> QueryResult (typed DataFrame + timing + source).

    from store import get_store
    res = get_store().select("SELECT ... WHERE { GRAPH <...> { ... } }")
    res.df, res.seconds, res.source, res.cached

Settings (environment or .env; values are never printed):
    STORE_BACKEND    local (default) | remote
    COVKG_MIRROR_DIR data/mirror
    SPARQL_ENDPOINT  only for remote
    STORE_CACHE      data/cache/results.sqlite  ("off" disables it)
    QUERY_TIMEOUT    seconds, default 120
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

from .cache import ResultCache
from .core import QueryResult, RawResult, StoreError, to_frame

ROOT = Path(__file__).resolve().parents[1]

PREFIXES = {
    "qb": "http://purl.org/linked-data/cube#",
    "qb4o": "http://purl.org/qb4olap/cubes#",
    "cdw": "http://bike-csecu.com/datasets/covid/cdw#",
    "cp": "http://bike-csecu.com/datasets/covid/cdw/covProperty#",
    "ca": "http://bike-csecu.com/datasets/covid/cdw/covAttribute#",
    "data": "http://bike-csecu.com/datasets/covid/cdw/data#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
}


def with_prefixes(query: str) -> str:
    """Prepend the standard PREFIX lines the query uses but does not declare itself."""
    declared = {m.lower() for m in re.findall(r"PREFIX\s+(\w*):", query, re.I)}
    used = set(re.findall(r"(?<![\w<#/])(\w+):\w", query))
    lines = [f"PREFIX {p}: <{iri}>" for p, iri in PREFIXES.items() if p in used and p.lower() not in declared]
    return ("\n".join(lines) + "\n" + query) if lines else query


class Store:
    def __init__(self, engine, cache: ResultCache | None = None):
        self.engine, self.cache = engine, cache

    @property
    def source(self) -> str:
        return self.engine.source

    def raw(self, query: str, timeout: float | None = None, use_cache: bool = True) -> tuple[RawResult, float, bool]:
        q = with_prefixes(query)
        if self.cache is not None and use_cache:
            t0 = time.perf_counter()
            hit = self.cache.get(q, self.engine.backend_id)
            if hit is not None:
                return hit[0], time.perf_counter() - t0, True
        raw, secs = self.engine.run(q, timeout)
        if self.cache is not None:
            self.cache.put(q, self.engine.backend_id, raw, secs)
        return raw, secs, False

    def select(self, query: str, types: dict[str, str] | None = None, timeout: float | None = None,
               use_cache: bool = True) -> QueryResult:
        raw, secs, cached = self.raw(query, timeout, use_cache)
        return QueryResult(df=to_frame(raw, types), seconds=secs, source=self.engine.source,
                           cached=cached, query=with_prefixes(query))


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def make_store(backend: str | None = None, **overrides) -> Store:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:  # pragma: no cover
        pass
    backend = (backend or os.getenv("STORE_BACKEND") or "local").lower()
    timeout = float(overrides.pop("timeout", None) or os.getenv("QUERY_TIMEOUT") or 120)
    if backend == "local":
        from .local import LocalEngine
        engine = LocalEngine(_abs(overrides.pop("mirror_dir", None) or os.getenv("COVKG_MIRROR_DIR") or "data/mirror"),
                             timeout=timeout)
    elif backend == "remote":
        from .remote import RemoteEngine
        endpoint = overrides.pop("endpoint", None) or os.getenv("SPARQL_ENDPOINT")
        if not endpoint:
            raise StoreError("STORE_BACKEND=remote needs SPARQL_ENDPOINT")
        engine = RemoteEngine(endpoint, timeout=timeout)
    else:
        raise StoreError(f"unknown STORE_BACKEND {backend!r} (local | remote)")
    cache_setting = overrides.pop("cache", None) or os.getenv("STORE_CACHE") or "data/cache/results.sqlite"
    cache = None if str(cache_setting).lower() == "off" else ResultCache(_abs(cache_setting))
    return Store(engine, cache)


_STORE: Store | None = None


def get_store() -> Store:
    """The process-wide store (opened once: opening the 6.5 GB mirror is cheap, but not free)."""
    global _STORE
    if _STORE is None:
        _STORE = make_store()
    return _STORE
