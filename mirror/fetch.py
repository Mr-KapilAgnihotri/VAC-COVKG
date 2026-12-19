"""
Download the CovKG Turtle dumps (the public SPARQL endpoint is gone; the dumps are the database).

Resumable: a partial file is kept as <name>.part and continued with an HTTP Range request; once its
size equals the server's Content-Length it is renamed. Why: three files are ~2 GB each and the
server drops connections (seven resumes were needed for spatiotemporal on 27 Nov 2026).
"""
from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

from . import config

# The server's chain runs ISRG Root YE -> Root X2 -> Root X1 through an expired cross-signature.
# OpenSSL's bundled roots follow that path and fail; the Windows trust store does not.
# truststore makes Python use the OS store (verification stays ON).
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover
    pass

UA = {"User-Agent": "covkg-mirror/1.0 (student research project)"}
CHUNK = 1 << 20


def _open(url: str, headers: dict | None = None, method: str = "GET"):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})}, method=method)
    return urllib.request.urlopen(req, timeout=60)


def parse_index(html: str) -> list[str]:
    """Hrefs of an Apache directory index, without sort links, the parent or absolute links."""
    hrefs = re.findall(r'href="([^"]+)"', html)
    return [h for h in hrefs if not h.startswith(("?", "/", "http", "#")) and h != "../"]


def list_files(base: str = config.DUMPS_URL) -> list[dict]:
    def links(url: str) -> list[str]:
        with _open(url) as r:
            return parse_index(r.read().decode("utf-8", "replace"))

    files = []
    for h in links(base):
        if h in config.SKIP_DIRS:
            continue
        if h.endswith("/"):
            for f in links(base + h):
                if not f.endswith("/"):
                    files.append({"folder": h.rstrip("/"), "name": urllib.parse.unquote(f), "url": base + h + f})
        else:
            files.append({"folder": "", "name": urllib.parse.unquote(h), "url": base + h})
    for f in files:
        with _open(f["url"], method="HEAD") as r:
            f["bytes"] = int(r.headers.get("Content-Length", 0))
            f["last_modified"] = r.headers.get("Last-Modified")
    return files


def local_path(f: dict, dumps_dir: Path = config.DUMPS_DIR) -> Path:
    return dumps_dir / f["folder"] / f["name"] if f["folder"] else dumps_dir / f["name"]


def is_complete(f: dict, dumps_dir: Path = config.DUMPS_DIR) -> bool:
    p = local_path(f, dumps_dir)
    return p.exists() and p.stat().st_size == f["bytes"]


def download(f: dict, dumps_dir: Path = config.DUMPS_DIR, attempts: int = 20) -> Path:
    dest = local_path(f, dumps_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if is_complete(f, dumps_dir):
        print(f"  ok      {f['name']} (already complete)")
        return dest
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        if have >= f["bytes"] > 0:
            break
        try:
            with _open(f["url"], {"Range": f"bytes={have}-"} if have else {}) as r:
                if have and r.status != 206:          # server ignored Range: start again
                    have = 0
                t0, done, last = time.time(), have, 0.0
                with open(part, "ab" if have else "wb") as out:
                    while chunk := r.read(CHUNK):
                        out.write(chunk)
                        done += len(chunk)
                        if time.time() - last > 15:
                            last = time.time()
                            rate = (done - have) / max(last - t0, 1e-6) / 1e6
                            print(f"  ..      {f['name']} {done/1e6:,.0f}/{f['bytes']/1e6:,.0f} MB "
                                  f"({rate:.1f} MB/s)", flush=True)
        except Exception as e:  # noqa: BLE001  network drop -> resume
            print(f"  retry {attempt} {f['name']}: {e.__class__.__name__}: {e}", flush=True)
            time.sleep(min(60, 5 * attempt))
    size = part.stat().st_size if part.exists() else 0
    if size != f["bytes"]:
        raise RuntimeError(f"{f['name']}: got {size} of {f['bytes']} bytes")
    part.replace(dest)
    print(f"  done    {f['name']} ({size/1e6:,.1f} MB)", flush=True)
    return dest


def write_manifest(files: list[dict], dumps_dir: Path = config.DUMPS_DIR) -> Path:
    dumps_dir.mkdir(parents=True, exist_ok=True)
    out = dumps_dir / "manifest.json"
    out.write_text(json.dumps({"base": config.DUMPS_URL, "listed": time.strftime("%Y-%m-%d %H:%M:%S"),
                               "files": files}, indent=1), encoding="utf-8")
    return out


def read_manifest(dumps_dir: Path = config.DUMPS_DIR) -> list[dict]:
    p = dumps_dir / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8"))["files"] if p.exists() else []


def fetch_all(only: list[str] = (), dumps_dir: Path = config.DUMPS_DIR, download_files: bool = True) -> list[dict]:
    files = list_files()
    write_manifest(files, dumps_dir)
    for f in files:
        print(f"  {f['bytes']/1e6:10,.1f} MB  {f['folder'] + '/' if f['folder'] else ''}{f['name']}")
    print(f"  {sum(f['bytes'] for f in files)/1e6:10,.1f} MB  total, {len(files)} files")
    if download_files:
        want = [w.lower() for w in only]
        for f in sorted(files, key=lambda f: f["bytes"]):          # small files first
            if not want or any(w in (f["folder"] + f["name"]).lower() for w in want):
                download(f, dumps_dir)
    return files
