"""
PROBE THE CovKG SPARQL ENDPOINT: find out what it really holds.

    python tools\\probe_covkg.py                       (uses the public endpoint)
    python tools\\probe_covkg.py --endpoint URL        (any other SPARQL endpoint)

Only the Python standard library is used, so it runs in the existing venv.
It sends a few read-only discovery queries, one after another, and writes:

    data/covkg_probe.json   every query, its time, and its answer (send this file back)

and prints a short summary. Nothing is ever written to the endpoint.

Why discovery first: the paper describes the schema (QB4OLAP cuboids, levels,
measures), but the chatbot must be built on what the live endpoint actually
contains: its graph names, its exact IRIs, its countries and its date range.
"""
from __future__ import annotations

import argparse
import json
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_ENDPOINT = "https://covkg.bike-csecu.com/sparql/"
# A 404 often means only the path differs: Virtuoso's usual path is /sparql (no slash).
# If the given address fails, these are tried in turn.
FALLBACKS = ["https://covkg.bike-csecu.com/sparql", "http://covkg.bike-csecu.com/sparql/",
             "http://covkg.bike-csecu.com/sparql", "https://covkg.bike-csecu.com/",
             "https://bike-csecu.com/sparql", "https://bike-csecu.com/sparql/"]
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "covkg_probe.json"   # --out overrides

PREFIXES = """PREFIX qb:   <http://purl.org/linked-data/cube#>
PREFIX qb4o: <http://purl.org/qb4olap/cubes#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX owl:  <http://www.w3.org/2002/07/owl#>
PREFIX rdf:  <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
"""

# (name, purpose, query). Every query is small and has a LIMIT, so a busy public server copes.
DISCOVERY = [
    ("alive", "Does the endpoint answer at all?",
     "SELECT ?s ?p ?o WHERE { ?s ?p ?o } LIMIT 3"),
    ("graphs", "Which named graphs exist (CovKG may be split into one graph per cuboid)?",
     "SELECT DISTINCT ?g WHERE { GRAPH ?g { ?s ?p ?o } } LIMIT 200"),
    ("datasets", "Which QB data sets (cuboid instances) are declared?",
     "SELECT DISTINCT ?ds ?structure WHERE { ?ds a qb:DataSet . OPTIONAL { ?ds qb:structure ?structure } } LIMIT 100"),
    ("cuboid_components", "Which measures and levels make up each cuboid?",
     """SELECT ?cuboid ?measure ?agg ?level ?card WHERE {
          ?cuboid a qb:DataStructureDefinition ; qb:component ?c .
          OPTIONAL { ?c qb:measure ?measure . OPTIONAL { ?c qb4o:aggregateFunction ?agg } }
          OPTIONAL { ?c qb4o:level ?level . OPTIONAL { ?c qb4o:cardinality ?card } }
        } LIMIT 500"""),
    ("dimensions", "Dimensions, their hierarchies and levels",
     """SELECT ?dim ?dimLabel ?hier ?level WHERE {
          ?dim a qb:DimensionProperty .
          OPTIONAL { ?dim rdfs:label ?dimLabel }
          OPTIONAL { ?dim qb4o:hasHierarchy ?hier . OPTIONAL { ?hier qb4o:hasLevel ?level } }
        } LIMIT 500"""),
    ("hierarchy_steps", "Roll-up steps: child level -> parent level via which property",
     """SELECT ?hier ?child ?parent ?rollup WHERE {
          ?step a qb4o:HierarchyStep ; qb4o:childLevel ?child ; qb4o:parentLevel ?parent .
          OPTIONAL { ?step qb4o:inHierarchy ?hier } OPTIONAL { ?step qb4o:rollup ?rollup }
        } LIMIT 500"""),
    ("level_attributes", "Attributes of every level (names, ids, population ...)",
     """SELECT ?level ?attr ?range WHERE {
          ?level a qb4o:LevelProperty ; qb4o:hasAttribute ?attr .
          OPTIONAL { ?attr rdfs:range ?range }
        } LIMIT 1000"""),
    ("measures", "Measures and their labels",
     "SELECT ?m ?label WHERE { ?m a qb:MeasureProperty . OPTIONAL { ?m rdfs:label ?label } } LIMIT 100"),
    ("member_counts", "How many members each level has (CovKG reports ~6,210 in total)",
     """SELECT ?level (COUNT(?m) AS ?members) WHERE { ?m qb4o:memberOf ?level }
        GROUP BY ?level ORDER BY DESC(?members) LIMIT 100"""),
    ("observation_sample", "Two observations of every data set, with all their properties",
     None),   # built per data set below
    ("member_sample", "Three members of every level, with all their properties",
     None),   # built per level below
    ("countries", "Every country name in the knowledge graph (is Germany there, and in which data?)",
     """SELECT DISTINCT ?member ?p ?name WHERE {
          ?member qb4o:memberOf ?level . FILTER(CONTAINS(LCASE(STR(?level)), "country"))
          ?member ?p ?name . FILTER(isLiteral(?name))
        } LIMIT 400"""),
    ("germany", "Any level member whose literal mentions Germany / Deutschland",
     """SELECT DISTINCT ?member ?level ?p ?v WHERE {
          ?member qb4o:memberOf ?level ; ?p ?v . FILTER(isLiteral(?v))
          FILTER(REGEX(STR(?v), "german|deutschland", "i"))
        } LIMIT 50"""),
    ("days", "First and last day in the time dimension",
     """SELECT (MIN(?d) AS ?first) (MAX(?d) AS ?last) (COUNT(?day) AS ?n) WHERE {
          ?day qb4o:memberOf ?level . FILTER(CONTAINS(LCASE(STR(?level)), "day"))
          ?day ?p ?d . FILTER(CONTAINS(LCASE(STR(?p)), "dayname"))
        }"""),
    ("sameas_sample", "Links to Wikidata / GeoNames / DBpedia (owl:sameAs)",
     "SELECT ?s ?o WHERE { ?s owl:sameAs ?o } LIMIT 30"),
    ("speed_aggregate", "Speed test: one real aggregation over the largest cuboid",
     None),   # built after the data sets are known
]


_STORE = None   # set by --mirror: queries go to a local pyoxigraph store instead of HTTP


def run_local(query: str) -> tuple[dict | None, float, str | None]:
    """Same contract as run(), against the local mirror (all named graphs as the default graph)."""
    t0 = time.perf_counter()
    try:
        res = _STORE.query(PREFIXES + query, use_default_graph_as_union=True)   # discovery only: counts here may repeat per graph
        names = [v.value for v in res.variables]
        bindings = [{n: {"value": sol[n].value} for n in names if sol[n] is not None} for sol in res]
        return {"results": {"bindings": bindings}}, time.perf_counter() - t0, None
    except Exception as e:  # noqa: BLE001
        return None, time.perf_counter() - t0, f"{e.__class__.__name__}: {e}"


def run(endpoint: str, query: str, timeout: int) -> tuple[dict | None, float, str | None]:
    """Send one SELECT; return (json, seconds, error)."""
    if _STORE is not None:
        return run_local(query)
    body = urllib.parse.urlencode({"query": PREFIXES + query,
                                   "format": "application/sparql-results+json",
                                   "timeout": str(timeout * 1000)}).encode()   # Virtuoso: ms
    req = urllib.request.Request(endpoint, data=body, method="POST", headers={
        "Accept": "application/sparql-results+json",
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "va-chatbot-probe/1.0 (student project; read-only)"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout + 10, context=ssl.create_default_context()) as r:
            raw = r.read().decode("utf-8", "replace")
        dt = time.perf_counter() - t0
        try:
            return json.loads(raw), dt, None
        except json.JSONDecodeError:
            return None, dt, "not JSON: " + raw[:300]
    except urllib.error.HTTPError as e:
        return None, time.perf_counter() - t0, f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:400]}"
    except Exception as e:  # noqa: BLE001  (network errors, timeouts, TLS)
        return None, time.perf_counter() - t0, f"{e.__class__.__name__}: {e}"


def rows(js: dict | None) -> list[dict]:
    if not js:
        return []
    return [{k: v.get("value") for k, v in b.items()} for b in js.get("results", {}).get("bindings", [])]


def main(argv: list[str] | None = None) -> int:
    global _STORE, OUT
    _STORE = None
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    ap.add_argument("--mirror", help="path of a pyoxigraph store (tools/load_mirror.py builds it)")
    ap.add_argument("--timeout", type=int, default=60, help="seconds per query")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    OUT = Path(a.out)
    if a.mirror:
        import pyoxigraph
        _STORE = pyoxigraph.Store.read_only(a.mirror)
        a.endpoint = "mirror:" + a.mirror
    out = {"endpoint": a.endpoint, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "results": {}}

    def ask(name: str, purpose: str, q: str) -> list[dict]:
        js, dt, err = run(a.endpoint, q, a.timeout)
        r = rows(js)
        out["results"][name] = {"purpose": purpose, "query": q, "seconds": round(dt, 2),
                                "error": err, "rows": r}
        status = f"ERROR {err[:90]}" if err else f"{len(r)} rows"
        print(f"  {name:22} {dt:6.1f} s  {status}")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")   # save as we go
        return r

    print(f"Probing {a.endpoint}\n")
    datasets, levels = [], []
    for name, purpose, q in DISCOVERY:
        if name == "alive" and _STORE is not None:
            out["results"]["alive"] = {"purpose": purpose, "tried": [{"endpoint": a.endpoint}]}
        elif name == "alive":
            tried = []
            for ep in [a.endpoint] + [f for f in FALLBACKS if f != a.endpoint]:
                js, dt, err = run(ep, q, min(a.timeout, 30))
                tried.append({"endpoint": ep, "seconds": round(dt, 2), "error": err})
                print(f"  try {ep:45} {'OK' if not err else err[:70]}")
                if not err and js is not None and "results" in js:
                    a.endpoint = out["endpoint"] = ep
                    break
            out["results"]["alive"] = {"purpose": purpose, "tried": tried}
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
            if tried[-1]["error"]:
                print("\nNo address answered as a SPARQL endpoint. The server may be down right now.")
                print("Saved the attempts to", OUT, "- please send that file back.")
                return 1
            print(f"\nUsing {a.endpoint}\n")
        elif name == "datasets":
            datasets = [r["ds"] for r in ask(name, purpose, q)]
        elif name == "member_counts":
            levels = [r["level"] for r in ask(name, purpose, q)]
        elif name == "observation_sample":
            for ds in datasets[:15]:   # noqa: one small query per data set
                ask(f"obs::{ds.rsplit('#', 1)[-1].rsplit('/', 1)[-1]}", purpose,
                    f"""SELECT ?o ?p ?v WHERE {{ {{ SELECT ?o WHERE {{ ?o qb:dataSet <{ds}> }} LIMIT 2 }}
                         ?o ?p ?v }} LIMIT 60""")
        elif name == "member_sample":
            for lv in levels[:40]:
                ask(f"members::{lv.rsplit('#', 1)[-1].rsplit('/', 1)[-1]}", purpose,
                    f"""SELECT ?m ?p ?v WHERE {{ {{ SELECT ?m WHERE {{ ?m qb4o:memberOf <{lv}> }} LIMIT 3 }}
                         ?m ?p ?v }} LIMIT 60""")
        elif name == "speed_aggregate":
            st = [d for d in datasets if "spatio" in d.lower()] or datasets[:1]
            if st:
                ask(name, purpose, f"""SELECT ?day (SUM(xsd:decimal(?c)) AS ?confirmed) WHERE {{
                        ?o qb:dataSet <{st[0]}> ; ?measure ?c ; ?dayProp ?day .
                        FILTER(CONTAINS(LCASE(STR(?measure)), "confirmed"))
                        FILTER(CONTAINS(LCASE(STR(?dayProp)), "#day"))
                      }} GROUP BY ?day ORDER BY ?day LIMIT 50""".replace(
                    "SELECT", "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\nSELECT", 1))
        else:
            ask(name, purpose, q)

    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    ok = sum(1 for r in out["results"].values() if not r.get("error"))
    print(f"\n{ok} of {len(out['results'])} queries answered. Saved to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
