"""
What an answer's provenance points at, written once per data build (docs/DESIGN_V2.md, phase D.5):

    python -m mirror.fingerprint           (hashes the 5.8 GB of dumps; a few seconds on an SSD)

  data/dump_fingerprints.json   each dump file: named graph, published date, size and SHA-256, so a researcher
                                can check that their copy is the one the answers came from (the site only gives
                                a size and a date, and is not always up);
  data/member_links.json        CovKG's own owl:sameAs links of places and occupations (Wikidata, GeoNames,
                                ESCO), so links are shown without a query and without the site.
Links are only ever read from CovKG; a member without one gets none.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mirror import config
from mirror.fetch import local_path, read_manifest

FINGERPRINTS = config.ROOT / "data" / "dump_fingerprints.json"
LINKS = config.ROOT / "data" / "member_links.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_dumps(files: list[dict], dumps_dir: Path = config.DUMPS_DIR) -> dict:
    """{named graph: {...}}; a file that is missing or not the published size is an error, not a guess."""
    paths = [local_path(f, dumps_dir) for f in files]
    for f, p in zip(files, paths):
        if not p.exists() or p.stat().st_size != f["bytes"]:
            raise SystemExit(f"{p} is missing or not the published size ({f['bytes']} bytes)")
    with ThreadPoolExecutor(4) as pool:
        hashes = list(pool.map(sha256, paths))
    return {config.GRAPH_BASE + (f["folder"] or "cdw"): {
        "file": (f["folder"] + "/" if f["folder"] else "") + f["name"], "url": f.get("url"), "bytes": f["bytes"],
        "last_modified": f.get("last_modified"), "sha256": h} for f, h in zip(files, hashes)}


def clean_link(url: str) -> tuple[str, str] | None:
    """(kind, working URL). CovKG's links have a few misspellings ("/entiy/"): the identifier is kept."""
    if "wikidata" in url and (m := re.search(r"/(Q\d+)$", url)):
        return "wikidata", f"https://www.wikidata.org/wiki/{m[1]}"
    if "geonames" in url and (m := re.search(r"/(\d+)/?", url)):
        return "geonames", f"https://www.geonames.org/{m[1]}"
    if "data.europa.eu/esco" in url:
        return "esco", url
    return None


def member_links(store) -> dict[str, dict[str, str]]:
    df = store.select('SELECT DISTINCT ?s ?o WHERE { GRAPH ?g { ?s <http://www.w3.org/2002/07/owl#sameAs> ?o } '
                      'FILTER(!REGEX(STR(?s), "#(Day|Month|Year)#|covProperty")) }', timeout=600).df
    out: dict[str, dict[str, str]] = {}
    for s, o in sorted(zip(df["s"].astype(str), df["o"].astype(str))):
        link = clean_link(o)
        if link:
            out.setdefault(s, {}).setdefault(*link)
    return out


def main() -> int:
    from store.engine import make_store
    t = time.time()
    data = {"generated": time.strftime("%Y-%m-%d"), "site": config.DUMPS_URL, "graphs": fingerprint_dumps(read_manifest())}
    FINGERPRINTS.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"{len(data['graphs'])} dump files fingerprinted ({time.time() - t:.0f} s) -> {FINGERPRINTS.name}")
    links = member_links(make_store(cache="off"))
    LINKS.write_text(json.dumps(links, indent=0, ensure_ascii=False), encoding="utf-8")
    print(f"{len(links)} members with outside links -> {LINKS.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
