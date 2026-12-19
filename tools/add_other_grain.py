"""Add `other_grain` (which levels of each non-geographic dimension every country names) to an existing
data/catalog.json, without the full schema_sync rebuild (about 15 minutes).

    python -m tools.add_other_grain
"""
from __future__ import annotations

import json
import time

from backend import schema_sync as ss
from backend.catalog import CATALOG_PATH, MEMBER_INDEX_PATH
from store.engine import make_store


def main() -> int:
    t0 = time.perf_counter()
    store = make_store(timeout=3600)
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    mem = json.loads(MEMBER_INDEX_PATH.read_text(encoding="utf-8"))
    members = mem["members"] if isinstance(mem, dict) and "members" in mem else mem
    by_iri = {m["iri"]: m for m in members} if isinstance(members, list) else members

    def country_of(iri):
        e, seen = by_iri.get(iri), 0
        while e and seen < 6:
            if e["level"] == "country":
                return e["name"]
            e, seen = by_iri.get(e.get("parent")) if e.get("parent") else None, seen + 1
        return None
    region_country = {i: country_of(i) for i, e in by_iri.items() if e["level"] in ("adm1", "adm2")}
    schema = {"levels": cat["levels"]}
    for key, C in cat["cuboids"].items():
        if C.get("has_data") and C.get("other_levels") and C.get("geo_levels"):
            t = time.perf_counter()
            C["other_grain"] = ss.other_grain(store, schema, C["graph"], C["geo_levels"], C["other_levels"], region_country)
            print(f"{key}: {json.dumps(C['other_grain'])[:300]}  ({time.perf_counter() - t:.1f} s)", flush=True)
    CATALOG_PATH.write_text(json.dumps(cat, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"done in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
