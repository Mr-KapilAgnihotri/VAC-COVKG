"""
Data-quality audit of the CovKG mirror (docs/DESIGN_V2.md §2.6). Finds values that would make answers wrong,
writes them as a small QUALITY GRAPH next to the data, and records the counts in data/catalog.json:

    python -m mirror.audit                  (needs data/mirror and data/catalog.json; about 15 minutes)
    python -m mirror.audit --overlap-only   (only the overlapping-categories check, after an audit)

Rules (each one only flags or excludes values; it never invents a replacement):
  R1 values per record   a record holding several values of one measure:
                          - max_is_total: the largest value is >= the sum of the others in EVERY such record
                            (comorbidity: age groups + the all-ages total) -> the largest value is used;
                          - contaminated: other values equal another data set's values for the same region-day
                            (core cases for Kosice and 17 Turkish provinces carry occupation values) -> those values
                            are dropped; a record with no value left, or more than one, is quarantined.
  R2 derived series       a country whose daily series in a data set only repeats another data set's records
                          (Turkey's "core" cases are its occupation records) -> the country is unusable there.
  R3 running totals       a running total that falls: a short dip that recovers is quarantined (a low glitch);
                          a lasting fall quarantines the earlier values above the new level (start-up corruption
                          or an upward error later revised), so what is left never falls.

Quality graph (https://bike-csecu.com/datasets/CovKG/graph/quality), vocabulary dq: (QUALITY_NS):
    <observation> dq:dropConfirmed "57" .        # a contaminating value of that observation, for one measure
    <observation> dq:quarantinedDeaths "R3 running total falls" .   # per measure
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from mirror import config

QUALITY_GRAPH = "https://bike-csecu.com/datasets/CovKG/graph/quality"
QUALITY_NS = "https://bike-csecu.com/datasets/CovKG/quality#"
GLITCH_DAYS = 7            # a fall that recovers within this many values is a low glitch
LOG = print


# ------------------------------------------------------------------------- pure rules (unit-tested)
def classify_multi(groups: list[list[float]], exact_share: float = 0.10) -> str:
    """groups = the values of each multi-valued record. 'max_is_total' when (a) in EVERY record the largest value is
    at least the sum of the others, and (b) there is positive evidence of a total: among records with 3+ values, at
    least `exact_share` have the largest value EQUAL to the sum of the others (within 2%). (a) alone proves nothing
    for two values (the larger always wins). Else 'other'."""
    if not groups:
        return "single"
    if not all(max(g) >= sum(g) - max(g) for g in groups):
        return "other"
    big = [g for g in groups if len(g) >= 3]
    exact = sum(1 for g in big if abs(max(g) - (sum(g) - max(g))) <= 0.02 * max(g))
    return "max_is_total" if big and exact >= exact_share * len(big) else "other"


def resolve_contaminated(values: list[str], foreign: set[str]) -> tuple[list[str], str | None]:
    """(values to drop, kept value or None). Drops values seen in the other data set that region-day."""
    keep = [v for v in values if v not in foreign]
    drop = [v for v in values if v in foreign]
    if len(keep) == 1:
        return drop, keep[0]
    return values, None                       # nothing or several left: the record cannot be trusted


def clean_running_total(values: list[float], glitch_days: int = GLITCH_DAYS) -> list[bool]:
    """Positions to quarantine in a running total (ordered by time) so that what is left never falls.

    A fall followed, within `glitch_days` values, by a recovery to the earlier level: the low values are the
    error (a glitch). A lasting fall: the earlier values above the new level are the error (garbled start,
    later revision). Kept values form a non-decreasing series."""
    n = len(values)
    bad = [False] * n
    kept: list[int] = []                      # indices of kept values, non-decreasing in value
    i = 0
    while i < n:
        v = values[i]
        if kept and v < values[kept[-1]]:
            level = values[kept[-1]]
            j = i
            while j < n and j - i < glitch_days and values[j] < level:
                j += 1
            if j < n and values[j] >= level:  # recovers soon: values i..j-1 are a dip
                for k in range(i, j):
                    bad[k] = True
                i = j
                continue
            while kept and values[kept[-1]] > v:   # lasting: the earlier, higher values go
                bad[kept.pop()] = True
        kept.append(i)
        i += 1
    return bad


# ------------------------------------------------------------------------- data access
def _store(writable: bool = False, path=None):
    import pyoxigraph as ox
    path = str(path or config.MIRROR_DIR)
    return ox.Store(path) if writable else ox.Store.read_only(path)


def _rows(store, q: str) -> list[dict]:
    from store.engine import with_prefixes
    res = store.query(with_prefixes(q))
    out = []
    for sol in res:
        out.append({v.value: (None if sol[v] is None else sol[v].value) for v in res.variables})
    return out


def _multi_records(store, graph: str, measure_iri: str) -> pd.DataFrame:
    rows = _rows(store, f"""SELECT ?o ?v WHERE {{ {{ SELECT ?o WHERE {{ GRAPH <{graph}> {{ ?o <{measure_iri}> ?x .
                 FILTER(?x != "") }} }} GROUP BY ?o HAVING (COUNT(?x) > 1) }}
                 GRAPH <{graph}> {{ ?o <{measure_iri}> ?v . FILTER(?v != "") }} }}""")
    return pd.DataFrame(rows, columns=["o", "v"])


def _region_day_values(store, cat: dict, key: str, measure_iri: str, obs: list[str] | None = None,
                       regions: list[str] | None = None) -> pd.DataFrame:
    """(o, r, dn, v) for a daily cuboid, every geography level; optionally only some observations or regions."""
    C = cat["cuboids"][key]
    lv = cat["levels"]
    frames = []
    only = ""
    if obs:
        only = "VALUES ?o { " + " ".join(f"<{o}>" for o in obs) + " }"
    # (regions cannot be listed in the query: their IRIs hold two '#'; they are filtered after it)
    for g in C["geo_levels"]:
        rows = _rows(store, f"""SELECT ?o ?r ?dn ?v WHERE {{ GRAPH <{C['graph']}> {{ {only}
                     ?o <{lv[g]['iri']}> ?r ; <{lv['day']['iri']}> ?d ; <{measure_iri}> ?v . FILTER(?v != "")
                     ?r <{lv[g]['name_attr']}> ?rn . ?d <{lv['day']['name_attr']}> ?dn }} }}""")
        frames.append(pd.DataFrame(rows, columns=["o", "r", "dn", "v"]))
    out = pd.concat(frames, ignore_index=True)
    return out[out["r"].isin(set(regions))] if regions else out


# ------------------------------------------------------------------------- the audit
def audit(store, cat: dict, members: list[dict] | None = None) -> tuple[dict, list[tuple[str, str, str]]]:
    """Returns (report for catalog.json, quality triples (subject, predicate local name, literal)).
    `members`: the member index (default: data/member_index.json), to place regions in countries."""
    global _RC
    _RC = _region_country(members)
    _SERIES.clear()
    report: dict = {"rules": "docs/DESIGN_V2.md §2.6", "multiplicity": {}, "contamination": {}, "derived": {},
                    "running_totals": {}}
    triples: list[tuple[str, str, str]] = []
    daily = [k for k, C in cat["cuboids"].items() if C.get("has_data") and C.get("time_level") == "day"]
    measures = {m: cat["measures"][m]["iri"] for m in ("Confirmed", "Deaths")}

    # R1: several values in one record
    for key, C in cat["cuboids"].items():
        if not C.get("has_data"):
            continue
        for m, iri in measures.items():
            t = time.perf_counter()
            df = _multi_records(store, C["graph"], iri)
            if df.empty:
                continue
            df["x"] = pd.to_numeric(df["v"], errors="coerce")
            groups = [g["x"].dropna().tolist() for _, g in df.groupby("o")]
            rule = classify_multi(groups)
            entry = {"records": len(groups), "rule": rule}
            if rule == "other" and key in daily:
                entry.update(_contamination(store, cat, key, m, iri, df, daily, triples))
            report["multiplicity"].setdefault(key, {})[m] = entry
            LOG(f"  R1 {key}/{m}: {len(groups):,} multi-valued records -> {entry} ({time.perf_counter() - t:.0f} s)")

    # R2: a country's daily series that only repeats another data set's records
    for key in daily:
        for m, iri in measures.items():
            _derived(store, cat, key, m, iri, daily, report)

    # R3: running totals that fall (countries classified cumulative)
    for key in daily:
        C = cat["cuboids"][key]
        for m, iri in measures.items():
            sem = C.get("measure_semantics", {}).get(m, {})
            for country, s in sem.items():
                if s.get("kind") != "cumulative":
                    continue
                t = time.perf_counter()
                df = _series(store, cat, key, iri, country)
                q, days = _running_total_quarantine(df)
                for o in q:
                    triples.append((o, f"quarantined{m}", "R3 running total falls"))
                report["running_totals"].setdefault(key, {}).setdefault(m, {})[country] = {
                    "values": int(len(df)), "series": int(df["r"].nunique()) if len(df) else 0,
                    "quarantined": len(days), "records": len(q), "start_garbled": _start_block(df, days),
                    "first": min(days)[1] if days else None, "last": max(days, key=lambda x: x[1])[1] if days else None}
                LOG(f"  R3 {key}/{m}/{country}: {len(q):,} of {len(df):,} values quarantined "
                    f"({time.perf_counter() - t:.0f} s)")
    report["quality_triples"] = len(triples)
    return report, triples


def _contamination(store, cat, key, m, iri, multi: pd.DataFrame, daily: list[str], triples: list) -> dict:
    obs = sorted(multi["o"].unique())
    where = _region_day_values(store, cat, key, iri, obs)[["o", "r", "dn"]].drop_duplicates("o")
    best = None
    for other in daily:
        countries = {_RC.get(r) for r in where["r"]}
        covered = set(cat["cuboids"][other].get("coverage", {}).get(m, {}))
        if other == key or not cat["cuboids"][other].get("other_levels") or not (countries & covered):
            continue      # a source is a data set with categories; candidates are ranked by how many records they
            #               resolve to ONE value: a data set that copies the core records (weather) resolves none
        foreign = _region_day_values(store, cat, other, iri, regions=sorted(where["r"].unique()))
        if foreign.empty:
            continue
        fv = foreign.groupby(["r", "dn"])["v"].apply(set).to_dict()
        merged = multi.merge(where, on="o")
        groups = list(merged.groupby(["o", "r", "dn"]))
        hits = sum(1 for (o, r, dn), g in groups if set(g["v"]) & fv.get((r, dn), set()))
        solved = sum(1 for (o, r, dn), g in groups if resolve_contaminated(list(g["v"]), fv.get((r, dn), set()))[1])
        if hits and (best is None or (solved, hits) > (best[4], best[1])):
            best = (other, hits, fv, merged, solved)
    if not best:
        return {"rule": "unexplained"}
    other, hits, fv, merged, _ = best
    resolved = quarantined = 0
    per_country: dict = {}
    for (o, r, dn), g in merged.groupby(["o", "r", "dn"]):
        drop, kept = resolve_contaminated(list(g["v"]), fv.get((r, dn), set()))
        e = per_country.setdefault(_RC.get(r) or "?", {"resolved": 0, "quarantined": 0, "first": dn, "last": dn})
        e["first"], e["last"] = min(e["first"], dn), max(e["last"], dn)
        e["resolved" if kept is not None else "quarantined"] += 1
        if kept is None:
            quarantined += 1
            triples.append((o, f"quarantined{m}", f"R1 values match the {other} data; true value unknown"))
        else:
            resolved += 1
            for v in drop:
                triples.append((o, f"drop{m}", v))
    countries = sorted({c for c in (_RC.get(r) for r in merged["r"]) if c})
    return {"rule": "contaminated", "source": other, "resolved": resolved, "quarantined": quarantined,
            "countries": countries, "by_country": per_country}


_RC: dict = {}


def _region_country(members: list[dict] | None = None) -> dict:
    """Region IRI -> country name, from the member index."""
    if members is None:
        from backend.catalog import MEMBER_INDEX_PATH
        members = json.loads(MEMBER_INDEX_PATH.read_text(encoding="utf-8"))["members"]
    if True:
        mem = {m["iri"]: m for m in members}

        def country(i):
            e, n = mem.get(i), 0
            while e and n < 6:
                if e["level"] == "country":
                    return e["name"]
                e, n = mem.get(e.get("parent")), n + 1
            return None
        return {i: country(i) for i, e in mem.items() if e["level"] in ("adm1", "adm2")}


def _derived(store, cat, key, m, iri, daily, report) -> None:
    C = cat["cuboids"][key]
    for country in C.get("coverage", {}).get(m, {}):
        mine = None
        for other in daily:
            if other == key or country not in cat["cuboids"][other].get("coverage", {}).get(m, {}):
                continue
            # derived = repeats a data set that holds SEVERAL records per region-day (one per occupation);
            # weather and urbanicity copy the core counts one-to-one, which is not derivation
            if cat["cuboids"][other].get("value_layout", {}).get("layout") != "split" or \
                    cat["cuboids"][key].get("value_layout", {}).get("layout") == "split":
                continue
            if mine is None:
                mine = _series(store, cat, key, iri, country)
            theirs = _series(store, cat, other, iri, country)
            a = mine.groupby(["r", "dn"])["v"].apply(list)
            b = theirs.groupby(["r", "dn"])["v"].apply(list)
            if len(a) == 0 or set(a.index) != set(b.index):
                continue
            # judged on region-days with ONE value (multi-valued records are R1's business): that value is one of
            # the other data set's values that day, or their sum
            one = [k for k in a.index if len(a[k]) == 1]
            if not one:
                continue
            inside = sum(1 for k in one if a[k][0] in b[k] or
                         float(a[k][0]) == sum(float(x) for x in b[k] if x not in ("", None)))
            a = a[one]
            if inside / len(a) >= 0.95:
                report["derived"].setdefault(key, {}).setdefault(m, {})[country] = {
                    "source": other, "region_days": int(len(a)), "values_from_source": round(inside / len(a), 3)}
                LOG(f"  R2 {key}/{m}/{country}: repeats the {other} records ({inside}/{len(a)} region-days)")


_SERIES: dict = {}


def _series(store, cat, key, iri, country) -> pd.DataFrame:
    if (key, iri, country) not in _SERIES:
        _SERIES[(key, iri, country)] = _fetch_series(store, cat, key, iri, country)
    return _SERIES[(key, iri, country)]


def _fetch_series(store, cat, key, iri, country) -> pd.DataFrame:
    C = cat["cuboids"][key]
    lv = cat["levels"]
    frames = []
    for g in C["geo_levels"]:
        up = (f"?r <{lv['adm2']['parent']['rollup']}> ?a1 . ?a1" if g == "adm2" else "?r")
        rows = _rows(store, f"""SELECT ?o ?r ?dn ?v WHERE {{ GRAPH <{C['graph']}> {{
              ?k <{lv['country']['name_attr']}> {json.dumps(country)} . {up} <{lv['adm1']['parent']['rollup']}> ?k .
              ?o <{lv[g]['iri']}> ?r ; <{lv['day']['iri']}> ?d ; <{iri}> ?v . FILTER(?v != "")
              ?d <{lv['day']['name_attr']}> ?dn }} }}""")
        frames.append(pd.DataFrame(rows, columns=["o", "r", "dn", "v"]))
    return pd.concat(frames, ignore_index=True)


def _running_total_quarantine(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return [], []
    df = df.assign(x=pd.to_numeric(df["v"], errors="coerce")).dropna(subset=["x"])
    # ONE value per region-day: records copied per category (air pollution: one per pollutant) and several values
    # in one record (R1) collapse to the largest; a quarantined region-day quarantines every record of it
    day = df.groupby(["r", "dn"])["x"].max().reset_index().sort_values(["r", "dn"])
    bad_days = set()
    for r, g in day.groupby("r", sort=False):
        bad = clean_running_total(g["x"].tolist())
        bad_days |= {(r, dn) for dn, b in zip(g["dn"], bad) if b}
    return sorted({o for o, r, dn in zip(df["o"], df["r"], df["dn"]) if (r, dn) in bad_days}), sorted(bad_days)


def _start_block(df: pd.DataFrame, days: list) -> dict | None:
    """When most series lose the same first days (every US county: 22 Jan - 8 Apr 2020), the dates of that block."""
    if not days or df.empty:
        return None
    first = df.groupby("r")["dn"].min()
    bad = pd.DataFrame(days, columns=["r", "dn"])
    lead = bad[bad["dn"].values == first.reindex(bad["r"]).values]["r"]           # series whose FIRST day is bad
    if len(lead) < 0.5 * len(first):
        return None
    span = bad[bad["r"].isin(set(lead))].groupby("r")["dn"].max()
    return {"series": int(len(lead)), "of": int(len(first)), "until": str(span.mode().iloc[0]),
            "from": str(first.min())}


def write_quality_graph(triples: list[tuple[str, str, str]], mirror_dir=None) -> None:
    import pyoxigraph as ox
    from pathlib import Path
    root = Path(mirror_dir or config.MIRROR_DIR)
    store = _store(writable=True, path=root)
    g = ox.NamedNode(QUALITY_GRAPH)
    store.remove_graph(g) if g in set(store.named_graphs()) else None
    quads = [ox.Quad(ox.NamedNode(s), ox.NamedNode(QUALITY_NS + p), ox.Literal(o), g) for s, p, o in triples]
    store.add_graph(g)
    store.bulk_extend(quads)
    store.flush()
    # cached query results of the mirror before this audit are no longer valid (store/local.py backend_id)
    from store.local import QUALITY_STAMP
    del store
    (root / QUALITY_STAMP).write_text(f"{len(quads)} quality triples, {time.ctime()}\n", encoding="utf-8")


def main() -> int:
    from backend.catalog import CATALOG_PATH
    t0 = time.perf_counter()
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    if "--overlap-only" in sys.argv:               # the audit has run; (re)compute only the overlap facts
        report = cat["data_quality"]
    else:
        report, triples = audit(_store(), cat)
        write_quality_graph(triples)
        cat["data_quality"] = report
    # overlapping categories need the rules above in force (comorbidity: one value per record)
    from backend import overlap
    from backend.catalog import MEMBER_INDEX_PATH, Catalog
    from store.engine import make_store
    members = json.loads(MEMBER_INDEX_PATH.read_text(encoding="utf-8"))["members"]
    report["overlap"] = overlap.detect(Catalog(cat, members), make_store(timeout=3600), log=LOG)
    report["seconds"] = round(time.perf_counter() - t0, 1)
    CATALOG_PATH.write_text(json.dumps(cat, indent=1, ensure_ascii=False), encoding="utf-8")
    LOG(f"quality graph: {report.get('quality_triples', 0):,} triples; catalog updated ({report['seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
