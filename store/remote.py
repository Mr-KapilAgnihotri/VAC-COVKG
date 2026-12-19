"""
The remote engine: the same SPARQL sent to a live endpoint (SPARQL 1.1 Protocol, JSON results).

CovKG's public endpoint is gone (404 since 27 Nov 2026); this exists so that one setting
(STORE_BACKEND=remote, SPARQL_ENDPOINT=...) switches back if it, or a copy, ever returns.

The remote store has no named graphs per cuboid, unless it was loaded the same way as the mirror.
Queries are written for the mirror's layout, so a remote endpoint must be loaded with the
mirror's graph names (python -m mirror.build documents them).
"""
from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request

from .core import QueryError, QueryTimeout, RawResult, StoreError, Term, check_read_only

try:  # the CovKG host's certificate chain needs the OS trust store (see mirror/fetch.py)
    import truststore
    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover
    pass


def parse_sparql_json(js: dict) -> RawResult:
    if "boolean" in js:
        return RawResult(["ask"], [[Term("literal", str(js["boolean"]).lower(),
                                         "http://www.w3.org/2001/XMLSchema#boolean")]])
    names = js["head"]["vars"]
    rows = []
    for b in js["results"]["bindings"]:
        row = []
        for n in names:
            v = b.get(n)
            if v is None:
                row.append(None)
            elif v["type"] == "uri":
                row.append(Term("uri", v["value"]))
            elif v["type"] == "bnode":
                row.append(Term("bnode", v["value"]))
            else:                                   # "literal" or the old "typed-literal"
                dt = v.get("datatype")
                if dt is None and "xml:lang" not in v:
                    dt = "http://www.w3.org/2001/XMLSchema#string"
                row.append(Term("literal", v["value"], dt, v.get("xml:lang")))
        rows.append(row)
    return RawResult(names, rows)


class RemoteEngine:
    source = "remote"

    def __init__(self, endpoint: str, timeout: float = 120):
        self.endpoint, self.timeout = endpoint, timeout

    @property
    def backend_id(self) -> str:
        return f"remote:{self.endpoint}"

    def run(self, query: str, timeout: float | None = None) -> tuple[RawResult, float]:
        check_read_only(query)
        tmo = timeout or self.timeout
        body = urllib.parse.urlencode({"query": query, "timeout": str(int(tmo * 1000))}).encode()  # Virtuoso: ms
        req = urllib.request.Request(self.endpoint, data=body, method="POST", headers={
            "Accept": "application/sparql-results+json",
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "covkg-chatbot/1.0 (read-only)"})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=tmo) as r:
                raw = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:300]
            raise (QueryError if e.code in (400, 414) else StoreError)(f"HTTP {e.code}: {msg}") from e
        except (socket.timeout, TimeoutError) as e:
            raise QueryTimeout(f"endpoint did not answer within {tmo:g} s") from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, (socket.timeout, TimeoutError)):
                raise QueryTimeout(f"endpoint did not answer within {tmo:g} s") from e
            raise StoreError(f"endpoint unreachable: {e.reason}") from e
        try:
            return parse_sparql_json(json.loads(raw)), time.perf_counter() - t0
        except (json.JSONDecodeError, KeyError) as e:
            raise StoreError(f"not a SPARQL JSON answer: {raw[:200]}") from e
