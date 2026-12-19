"""
A minimal SPARQL 1.1 Protocol endpoint over the local mirror (read-only).

    python tools\\sparql_server.py --port 7878        -> http://127.0.0.1:7878/sparql

Why it exists: the public CovKG endpoint is gone (404 since 27 Nov 2026), so the "remote" backend
cannot be measured against the real server. This endpoint lets the RemoteEngine run the SAME
queries over real HTTP with SPARQL JSON results: the benchmark then shows what the remote path costs
in itself (protocol, serialisation, parsing). A real remote server adds network round trips and
shared load on top, so these numbers are a LOWER bound for remote.

It also proves the claim "one setting switches the backend": STORE_BACKEND=remote
SPARQL_ENDPOINT=http://127.0.0.1:7878/sparql runs the chatbot over HTTP unchanged.
Only SELECT/ASK are accepted; it binds to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import io
import sys
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pyoxigraph as ox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from store.core import QueryError, check_read_only  # noqa: E402

STORE: ox.Store | None = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):          # quiet
        pass

    def _answer(self, query: str) -> None:
        try:
            check_read_only(query)
            res = STORE.query(query)
            buf = io.BytesIO()
            if isinstance(res, (bool, ox.QueryBoolean)):
                body = ('{"head": {}, "boolean": %s}' % str(bool(res)).lower()).encode()
            else:
                res.serialize(buf, ox.QueryResultsFormat.JSON)
                body = buf.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "application/sparql-results+json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (SyntaxError, QueryError, ValueError) as e:
            self._error(400, f"{e.__class__.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            self._error(500, f"{e.__class__.__name__}: {e}")

    def _error(self, code: int, msg: str) -> None:
        body = msg.encode("utf-8", "replace")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("query", [""])[0]
        self._answer(q) if q else self._error(400, "missing query")

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8", "replace")
        if self.headers.get("Content-Type", "").startswith("application/sparql-query"):
            q = raw
        else:
            q = urllib.parse.parse_qs(raw).get("query", [""])[0]
        self._answer(q) if q else self._error(400, "missing query")


def serve(mirror: str, port: int) -> ThreadingHTTPServer:
    global STORE
    STORE = ox.Store.read_only(mirror)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    return server


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirror", default=str(ROOT / "data" / "mirror"))
    ap.add_argument("--port", type=int, default=7878)
    a = ap.parse_args(argv)
    server = serve(a.mirror, a.port)
    print(f"SPARQL endpoint on http://127.0.0.1:{a.port}/sparql (mirror {a.mirror}); Ctrl+C to stop", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
