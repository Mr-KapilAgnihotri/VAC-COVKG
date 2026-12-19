"""
ONE-TIME ENRICHMENT: population of countries, states and districts, from Wikidata.

    python -m backend.enrich_population           -> data/population.json

CovKG holds no population figures, but its level members link to Wikidata with owl:sameAs
(e.g. a district -> http://www.wikidata.org/entity/Q10084). This step reads those links from the
mirror and asks the Wikidata Query Service for population (P1082), keeping the most recent value and
its year (P585). The answer is stored locally, so the chatbot stays offline afterwards and every
population it shows is labelled "according to Wikidata".

Only Wikidata entity IDs are sent; the request carries a generic client name.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from store import make_store  # noqa: E402

try:  # the OS trust store (see mirror/fetch.py)
    import truststore
    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover
    pass

OUT = ROOT / "data" / "population.json"
WDQS = "https://query.wikidata.org/sparql"
UA = {"User-Agent": "CovKG-analytics-chatbot/1.0 (research prototype; population lookup by Wikidata ID)",
      "Accept": "application/sparql-results+json"}
BATCH = 250
WD = "http://www.wikidata.org/entity/"


def sameas_links(store) -> dict[str, str]:
    """{member IRI: Wikidata QID} for countries, states and districts."""
    df = store.select(f"""SELECT DISTINCT ?m ?q WHERE {{ GRAPH ?g {{
            ?m qb4o:memberOf ?lvl . FILTER(?lvl IN (cp:country, cp:adm1, cp:adm2))
            ?m owl:sameAs ?q . FILTER(STRSTARTS(STR(?q), "{WD}")) }} }}""", timeout=600).df
    return {r["m"]: r["q"][len(WD):] for r in df.to_dict("records")}


def query_populations(qids: list[str]) -> dict[str, dict]:
    values = " ".join(f"wd:{q}" for q in qids)
    q = f"""SELECT ?item ?pop ?date WHERE {{ VALUES ?item {{ {values} }}
              ?item p:P1082 ?st . ?st ps:P1082 ?pop . OPTIONAL {{ ?st pq:P585 ?date }} }}"""
    req = urllib.request.Request(WDQS, data=urllib.parse.urlencode({"query": q}).encode(), headers=UA, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        rows = json.loads(r.read().decode("utf-8"))["results"]["bindings"]
    best: dict[str, dict] = {}
    for b in rows:
        qid = b["item"]["value"][len(WD):]
        year = b.get("date", {}).get("value", "")[:4] or None
        pop = int(float(b["pop"]["value"]))
        cur = best.get(qid)
        if cur is None or (year or "") > (cur["year"] or ""):       # the most recent figure
            best[qid] = {"population": pop, "year": year}
    return best


def main() -> int:
    store = make_store(timeout=600)
    links = sameas_links(store)
    qids = sorted(set(links.values()))
    print(f"  {len(links):,} members link to {len(qids):,} Wikidata items")
    pops: dict[str, dict] = {}
    for i in range(0, len(qids), BATCH):
        for attempt in range(3):
            try:
                pops.update(query_populations(qids[i:i + BATCH]))
                break
            except Exception as e:  # noqa: BLE001  network / rate limit: wait and retry
                print(f"  batch {i // BATCH + 1}: {e.__class__.__name__}: {e}; retrying", flush=True)
                time.sleep(10 * (attempt + 1))
        print(f"  {min(i + BATCH, len(qids)):,}/{len(qids):,} items asked, {len(pops):,} with a population", flush=True)
        time.sleep(1)                                               # be polite to the public service
    members = {iri: {**pops[q], "qid": q} for iri, q in links.items() if q in pops}
    OUT.write_text(json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "Wikidata P1082 via owl:sameAs",
                               "members": members}, indent=1), encoding="utf-8")
    print(f"  -> {OUT}: population for {len(members):,} of {len(links):,} linked members")
    return 0


if __name__ == "__main__":
    sys.exit(main())
