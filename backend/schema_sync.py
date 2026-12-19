"""
GENERATE THE CATALOG FROM THE KNOWLEDGE GRAPH ITSELF (nothing about the cube is hand-written).

    python -m backend.schema_sync              -> data/catalog.json + data/member_index.json
    python -m backend.schema_sync --no-semantics   skip the (slower) measure-semantics pass

What it reads, and from where:
  * the TBox (named graph .../graph/cdw): datasets -> cuboid structures -> measures, levels,
    aggregate functions; dimensions -> hierarchies -> levels; qb4o:HierarchyStep -> roll-up
    properties; level attributes (the "<level>Name" / "<level>ID" attributes);
  * the data graphs: observations per cuboid (data/mirror/load_stats.json), level members,
    which countries really have observations in a cuboid and at which grain (Admin1 or Admin2);
  * measure semantics per (cuboid, country): is the value a RUNNING TOTAL or a PER-PERIOD
    count? (CovKG mixes both: a plain SUM over days gives 8.1 billion US cases.)

Why generated: the catalog is the contract between the language side (NLU, LLM prompt) and the
query builder. Reading it from the graph means it cannot drift from the data, and the same code
works if the graph changes.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd

from mirror import config as mcfg
from store import Store, make_store

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "data" / "catalog.json"
MEMBER_INDEX_PATH = ROOT / "data" / "member_index.json"
SCHEMA = f"<{mcfg.SCHEMA_GRAPH}>"
TIME_ORDER = ["day", "month", "year"]                  # finest first
GEO_ORDER = ["adm2", "adm1", "country", "continent"]   # finest first
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug",
                                      "sep", "oct", "nov", "dec"], 1)}


def local(iri: str | None) -> str:
    """Local name: the part after the last '#' or '/' (CovKG IRIs may hold two '#')."""
    if not iri:
        return ""
    return re.split(r"[#/]", iri.rstrip("#/"))[-1]


def rows(store: Store, q: str, types: dict[str, str] | None = None) -> list[dict]:
    df = store.select(q, types=types).df
    return [{k: (None if pd.isna(v) else v) for k, v in r.items()} for r in df.astype(object).to_dict("records")]


# --------------------------------------------------------------------------- TBox

def read_tbox(store: Store) -> dict:
    g = SCHEMA
    datasets = rows(store, f"SELECT ?ds ?st WHERE {{ GRAPH {g} {{ ?ds a qb:DataSet ; qb:structure ?st }} }}")
    comps = rows(store, f"""SELECT ?st ?measure ?agg ?level ?card WHERE {{ GRAPH {g} {{ ?st qb:component ?c .
        OPTIONAL {{ ?c qb:measure ?measure OPTIONAL {{ ?c qb4o:aggregateFunction ?agg }} }}
        OPTIONAL {{ ?c qb4o:level ?level OPTIONAL {{ ?c qb4o:cardinality ?card }} }} }} }}""")
    dims = rows(store, f"""SELECT ?dim ?label ?hier ?level WHERE {{ GRAPH {g} {{ ?dim a qb:DimensionProperty .
        OPTIONAL {{ ?dim rdfs:label ?label }}
        OPTIONAL {{ ?dim qb4o:hasHierarchy ?hier OPTIONAL {{ ?hier qb4o:hasLevel ?level }} }} }} }}""")
    steps = rows(store, f"""SELECT ?child ?parent ?rollup ?hier WHERE {{ GRAPH {g} {{ ?s a qb4o:HierarchyStep ;
        qb4o:childLevel ?child ; qb4o:parentLevel ?parent . OPTIONAL {{ ?s qb4o:rollup ?rollup }}
        OPTIONAL {{ ?s qb4o:inHierarchy ?hier }} }} }}""")
    attrs = rows(store, f"""SELECT ?level ?attr ?range WHERE {{ GRAPH {g} {{ ?level a qb4o:LevelProperty ;
        qb4o:hasAttribute ?attr . OPTIONAL {{ ?attr rdfs:range ?range }} }} }}""")
    return {"datasets": datasets, "components": comps, "dimensions": dims, "steps": steps, "attributes": attrs}


def build_schema(tbox: dict) -> dict:
    levels: dict[str, dict] = {}

    def lv(iri: str) -> dict:
        return levels.setdefault(local(iri), {"iri": iri, "attributes": {}, "parent": None, "children": []})

    for a in tbox["attributes"]:
        rng = a["range"] or ""
        lv(a["level"])["attributes"][local(a["attr"])] = {
            "iri": a["attr"], "range": rng, "kind": "literal" if "XMLSchema#" in rng else "link"}
    for L in levels.values():
        names = [n for n, a in L["attributes"].items() if a["kind"] == "literal" and n.endswith("Name")]
        ids = [n for n, a in L["attributes"].items() if a["kind"] == "literal" and n.endswith("ID")]
        own = local(L["iri"])
        L["name_attr"] = next((L["attributes"][n]["iri"] for n in names if n.lower() == own.lower() + "name"),
                              L["attributes"][names[0]]["iri"] if names else None)
        L["id_attr"] = next((L["attributes"][n]["iri"] for n in ids if n.lower() == own.lower() + "id"),
                            L["attributes"][ids[0]]["iri"] if ids else None)
    # Repair: a step may name a level that exists nowhere else (cdw.ttl line 395 says
    # covProperty:pollutants, but the declared level with members is covProperty:pollutant).
    # Redirect such a step to the singular/plural twin that has attributes, and record the repair.
    repairs = []
    in_dims = {local(d["level"]) for d in tbox["dimensions"] if d["level"]}

    def resolve(iri: str) -> str:
        name = local(iri)
        if name in in_dims or levels.get(name, {}).get("attributes"):
            return iri
        for twin in (name[:-1] if name.endswith("s") else None, name + "s"):
            if twin and levels.get(twin, {}).get("attributes"):
                repairs.append(f"hierarchy step parent {name!r} is not a declared level; used {twin!r}")
                return levels[twin]["iri"]
        return iri

    for s in tbox["steps"]:
        parent_iri = resolve(s["parent"])
        c, p = lv(s["child"]), lv(parent_iri)
        c["parent"] = {"level": local(parent_iri), "rollup": s["rollup"]}
        if local(s["child"]) not in p["children"]:
            p["children"].append(local(s["child"]))
    for name in [n for n, L in levels.items() if not L["attributes"] and not L["children"] and not L["parent"]]:
        del levels[name]                              # the ghost level left behind by a repair

    dimensions: dict[str, dict] = {}
    for d in tbox["dimensions"]:
        key = local(d["dim"]).removesuffix("Dim")
        D = dimensions.setdefault(key, {"iri": d["dim"], "label": d["label"], "hierarchy": d["hier"], "levels": []})
        if d["level"]:
            lv(d["level"])["dimension"] = key
            if local(d["level"]) not in D["levels"]:
                D["levels"].append(local(d["level"]))
    for D in dimensions.values():                        # order levels finest -> coarsest by the steps
        def depth(name: str) -> int:
            n, L = 0, levels.get(name)
            while L and L["parent"]:
                n, L = n + 1, levels.get(L["parent"]["level"])
            return -n
        D["levels"].sort(key=depth)

    measures: dict[str, dict] = {}
    cuboid_parts: dict[str, dict] = defaultdict(lambda: {"measures": set(), "levels": {}})
    for c in tbox["components"]:
        part = cuboid_parts[c["st"]]
        if c["measure"]:
            m = measures.setdefault(local(c["measure"]), {"iri": c["measure"], "aggregates": set()})
            if c["agg"]:
                m["aggregates"].add(local(c["agg"]))
            part["measures"].add(local(c["measure"]))
        if c["level"]:
            part["levels"][local(c["level"])] = local(c["card"]) if c["card"] else None
    for m in measures.values():
        m["aggregates"] = sorted(m["aggregates"])
    return {"levels": levels, "dimensions": dimensions, "measures": measures, "cuboid_parts": cuboid_parts,
            "datasets": {d["ds"]: d["st"] for d in tbox["datasets"]}, "repairs": repairs}


def rollup_path(levels: dict, start: str, target: str) -> list[str] | None:
    """Roll-up property IRIs from `start` up to `target` (empty list if start == target)."""
    path, cur = [], start
    while cur != target:
        L = levels.get(cur)
        if not L or not L["parent"] or not L["parent"]["rollup"]:
            return None
        path.append(L["parent"]["rollup"])
        cur = L["parent"]["level"]
    return path


def chain(var: str, path: list[str], end: str) -> str:
    """'?m0 <r1> ?m1 . ?m1 <r2> ?end .' for a roll-up path (no triple when the path is empty)."""
    if not path:                                    # already at the target level
        return f"FILTER({var} = {end})" if var != end else ""
    parts, cur = [], var
    for i, r in enumerate(path):
        nxt = end if i == len(path) - 1 else f"{var}_{i}"
        parts.append(f"{cur} <{r}> {nxt} .")
        cur = nxt
    return " ".join(parts)


# --------------------------------------------------------------------------- data facts

def cuboid_key(dataset_iri: str) -> str:
    return local(dataset_iri).removesuffix("Dataset").lower()


def graphs_by_dataset(stats: dict) -> dict[str, dict]:
    return {v["dataset"]: {"graph": g, "folder": g.rsplit("/", 1)[-1], "observations": v.get("observations", 0)}
            for g, v in stats.get("graphs", {}).items() if v.get("dataset")}


def members(store: Store, schema: dict, skip: tuple[str, ...] = ("day",)) -> dict[str, dict]:
    """Every named level member: iri -> {level, name, id, parent, graphs}. Days are left out (dates are parsed)."""
    out: dict[str, dict] = {}
    for name, L in schema["levels"].items():
        if name in skip or not L.get("name_attr"):
            continue
        opt_id = f"OPTIONAL {{ ?m <{L['id_attr']}> ?id }}" if L.get("id_attr") else ""
        opt_par = f"OPTIONAL {{ ?m <{L['parent']['rollup']}> ?parent }}" if L["parent"] and L["parent"]["rollup"] else ""
        q = f"""SELECT DISTINCT ?g ?m ?name ?id ?parent WHERE {{ GRAPH ?g {{
                  ?m qb4o:memberOf <{L['iri']}> ; <{L['name_attr']}> ?name . {opt_id} {opt_par} }} }}"""
        for r in rows(store, q):
            e = out.setdefault(r["m"], {"level": name, "name": r["name"], "id": r["id"], "parent": r["parent"],
                                        "graphs": set()})
            e["graphs"].add(r["g"].rsplit("/", 1)[-1])
    return out


def country_coverage(store: Store, schema: dict, graph: str, geo_levels: list[str], countries: list[str]) -> dict:
    """For each country: the geography levels at which this cuboid has observations ([] = no data)."""
    levels = schema["levels"]
    name_attr = levels["country"]["name_attr"]
    out = {}
    for cn in countries:
        found = []
        for gl in geo_levels:
            path = rollup_path(levels, gl, "country")
            if path is None:
                continue
            lit = json.dumps(cn)
            ask = f"""ASK {{ GRAPH <{graph}> {{ ?cty <{name_attr}> {lit} . {chain('?m', path, '?cty')}
                       ?o <{levels[gl]['iri']}> ?m . }} }}"""
            if store.select(ask).df["ask"].iloc[0]:
                found.append(gl)
        out[cn] = found
    return out


def time_key(level: str, name: str) -> str:
    """Sortable key for a time member name: '2020-01-01' stays, '20-Jan' -> '2020-01', '2020' stays."""
    m = re.match(r"^(\d{2})-([A-Za-z]{3})$", name or "")
    if level == "month" and m:
        return f"20{m.group(1)}-{MONTHS[m.group(2).lower()]:02d}"
    return name


def classify(values: list[float], min_changes: int = 8, cumulative_max: float = 0.10,
             per_period_min: float = 0.20) -> dict:
    """Running total or per-period count? Look at the share of FALLS among the changes of a series.

    A running total can only rise (a few corrections aside); a per-period count rises and falls
    about equally often. Too few changes -> 'unknown'; in between -> 'mixed'.
    Measured on the mirror: running totals fall in 0-1 % of changes, per-period counts in 30-46 %,
    so the thresholds (10 % and 20 %) sit far from both.
    """
    diffs = [b - a for a, b in zip(values, values[1:]) if b != a]
    if len(diffs) < min_changes:
        return {"kind": "unknown", "changes": len(diffs), "falls": None}
    falls = sum(d < 0 for d in diffs) / len(diffs)
    kind = "cumulative" if falls <= cumulative_max else "per_period" if falls >= per_period_min else "mixed"
    return {"kind": kind, "changes": len(diffs), "falls": round(falls, 3)}


def measure_semantics(store: Store, schema: dict, graph: str, measures: list[str], time_level: str,
                      coverage: dict, regions_per_country: int = 3) -> dict:
    """Per measure and country: classify up to N regions' series and take the majority."""
    levels, M = schema["levels"], schema["measures"]
    T = levels[time_level]
    out = {m: {} for m in measures}
    layout_counts = defaultdict(lambda: {"times": 0, "multi": 0, "replicated": 0})
    for cn, geo in coverage.items():
        if not geo:
            continue
        gl = geo[0]                                     # the finest grain that has data
        L = levels[gl]
        path = rollup_path(levels, gl, "country")
        lit = json.dumps(cn)
        ids = rows(store, f"""SELECT DISTINCT ?id WHERE {{ GRAPH <{graph}> {{
                 ?cty <{levels['country']['name_attr']}> {lit} . {chain('?m', path, '?cty')}
                 ?m <{L['id_attr']}> ?id . ?o <{L['iri']}> ?m }} }} LIMIT {regions_per_country}""")
        per_region = {m: [] for m in measures}
        for r in ids:
            # COALESCE: an absent (OPTIONAL) or non-numeric value counts 0 instead of voiding the SUM
            sums = " ".join(f"(SUM(COALESCE(IF(?v{i} = \"\", 0, xsd:decimal(?v{i})), 0)) AS ?s{i})"
                            for i in range(len(measures)))
            opts = " ".join(f"OPTIONAL {{ ?o <{M[m]['iri']}> ?v{i} }}" for i, m in enumerate(measures))
            series = rows(store, f"""SELECT ?t {sums} (COUNT(?o) AS ?nobs) (COUNT(DISTINCT ?v0) AS ?ndist)
                        WHERE {{ GRAPH <{graph}> {{
                        ?cty <{levels['country']['name_attr']}> {lit} . {chain('?m', path, '?cty')}
                        ?m <{L['id_attr']}> {json.dumps(r['id'])} . ?o <{L['iri']}> ?m ; <{T['iri']}> ?tm .
                        ?tm <{T['name_attr']}> ?t . {opts} }} }} GROUP BY ?t""", types={"t": "string"})
            series.sort(key=lambda x: time_key(time_level, x["t"]))
            for x in series:
                layout_counts[cn]["times"] += 1
                if int(x["nobs"]) > 1:
                    layout_counts[cn]["multi"] += 1
                    layout_counts[cn]["replicated"] += int(x["ndist"]) <= 1
            for i, m in enumerate(measures):
                vals = [float(x[f"s{i}"]) for x in series if x[f"s{i}"] is not None]
                per_region[m].append({"region_id": r["id"], **classify(vals)})
        for m in measures:
            kinds = [x["kind"] for x in per_region[m] if x["kind"] != "unknown"]
            kind = max(set(kinds), key=kinds.count) if kinds else "unknown"
            if kinds and kinds.count(kind) <= len(kinds) / 2:
                kind = "mixed"
            out[m][cn] = {"kind": kind, "grain": gl, "regions": per_region[m]}
    return out, value_layout(layout_counts)


def value_layout(counts: dict) -> dict:
    """How a region's value for one time member is stored:
    single     - one observation (spatiotemporal, weather);
    split      - several observations with DIFFERENT values: parts to be summed (Slovakia's sub-regions);
    replicated - several observations carrying the SAME value, one per member of another dimension
                 (air pollution: one copy per pollutant). Summing copies would multiply the count."""
    by_country = {}
    for cn, c in counts.items():
        if not c["times"]:
            continue
        if c["multi"] <= 0.05 * c["times"]:
            by_country[cn] = "single"
        else:
            by_country[cn] = "replicated" if c["replicated"] >= 0.8 * c["multi"] else "split"
    kinds = set(by_country.values())
    layout = "split" if "split" in kinds else "replicated" if "replicated" in kinds else "single"
    return {"layout": layout, "by_country": by_country}


def measure_fill(store: Store, graph: str, measures: dict) -> dict:
    """Share of observations whose measure is a non-empty string."""
    out = {}
    for m, meta in measures.items():
        r = rows(store, f"""SELECT (COUNT(*) AS ?n) (SUM(IF(?v = "", 0, 1)) AS ?filled) WHERE {{
                           GRAPH <{graph}> {{ ?o <{meta['iri']}> ?v }} }}""")[0]
        n = int(r["n"] or 0)
        out[m] = {"values": n, "filled": int(r["filled"] or 0), "share": round((r["filled"] or 0) / n, 3) if n else 0}
    return out


def time_grains(store: Store, schema: dict, graph: str, time_levels: list[str]) -> dict:
    """How observations are dated. In the occupation cuboid the US rows carry an EMPTY day member
    (ontology#Day#) and only a year, while Slovakia and Turkey are dated by day. A query that filters
    on day names silently drops the yearly rows, so the builder must know they exist."""
    lv = schema["levels"]
    finest = time_levels[0]
    out = {"finest": finest, "levels": time_levels, "observations": 0, "dated_at_finest": 0}
    r = rows(store, f"""SELECT (COUNT(?o) AS ?n) (SUM(IF(BOUND(?nm), 1, 0)) AS ?dated) WHERE {{ GRAPH <{graph}> {{
                ?o <{lv[finest]['iri']}> ?t . OPTIONAL {{ ?t <{lv[finest]['name_attr']}> ?nm }} }} }}""")[0]
    out["observations"], out["dated_at_finest"] = int(r["n"] or 0), int(r["dated"] or 0)
    out["coarser_only"] = {}
    if out["observations"] > out["dated_at_finest"]:
        for coarse in time_levels[1:]:
            k = rows(store, f"""SELECT (COUNT(?o) AS ?n) WHERE {{ GRAPH <{graph}> {{
                        ?o <{lv[finest]['iri']}> ?t ; <{lv[coarse]['iri']}> ?c . ?c <{lv[coarse]['name_attr']}> ?cn .
                        FILTER NOT EXISTS {{ ?t <{lv[finest]['name_attr']}> ?x }} }} }}""")[0]["n"]
            if k:
                out["coarser_only"][coarse] = int(k)
    return out


def coverage(store: Store, schema: dict, graph: str, geo_levels: list[str], time_level: str,
             measures: dict, coarser: dict, region_country: dict) -> dict:
    """First and last time member with a value, per measure and country: "the US data ends on 2021-06-10"."""
    lv = schema["levels"]
    T = lv[time_level]
    out: dict = {}
    # days sort by name; months/years by their numeric ID, mapped back to names below
    key_attr = T["name_attr"] if time_level == "day" else T["id_attr"]
    names = {}
    if time_level != "day":
        for r in rows(store, f"""SELECT DISTINCT ?id ?nm WHERE {{ GRAPH <{graph}> {{ ?t <{T['id_attr']}> ?id ;
                                   <{T['name_attr']}> ?nm }} }}""", types={"id": "string", "nm": "string"}):
            names[int(r["id"])] = time_key(time_level, r["nm"])
    ktype = "string" if time_level == "day" else "int"
    for m, meta in measures.items():
        per_country: dict = {}
        for g in geo_levels:
            # grouped by REGION (cheap), then rolled up to countries here with the member index
            res = rows(store, f"""SELECT ?r (MIN(?k) AS ?first) (MAX(?k) AS ?last) (COUNT(?o) AS ?n) WHERE {{ GRAPH <{graph}> {{
                         ?o <{meta['iri']}> ?v . FILTER(?v != "") ?o <{lv[g]['iri']}> ?r . ?r <{lv[g]['name_attr']}> ?rn .
                         ?o <{T['iri']}> ?t . ?t <{key_attr}> ?kraw .
                         BIND({'?kraw' if time_level == 'day' else 'xsd:integer(?kraw)'} AS ?k) }} }} GROUP BY ?r""",
                       types={"first": ktype, "last": ktype})
            for r in res:
                cn = region_country.get(r["r"])
                if not cn:
                    continue
                f, l_ = (r["first"], r["last"]) if time_level == "day" else (names.get(int(r["first"])), names.get(int(r["last"])))
                e = per_country.setdefault(cn, {"first": f, "last": l_, "values": 0})
                e["first"], e["last"] = min(e["first"], f), max(e["last"], l_)
                e["values"] += int(r["n"])
            for coarse in coarser:                  # rows dated only by a coarser level (US occupation: year)
                C = lv[coarse]
                res = rows(store, f"""SELECT ?r (MIN(?y) AS ?first) (MAX(?y) AS ?last) (COUNT(?o) AS ?n) WHERE {{ GRAPH <{graph}> {{
                             ?o <{meta['iri']}> ?v . FILTER(?v != "") ?o <{lv[g]['iri']}> ?r . ?r <{lv[g]['name_attr']}> ?rn .
                             ?o <{T['iri']}> ?t . FILTER NOT EXISTS {{ ?t <{T['name_attr']}> ?x }}
                             ?o <{C['iri']}> ?c . ?c <{C['name_attr']}> ?y }} }} GROUP BY ?r""",
                           types={"first": "string", "last": "string"})
                for r in res:
                    cn = region_country.get(r["r"])
                    if not cn:
                        continue
                    e = per_country.setdefault(cn, {"first": None, "last": None, "values": 0})
                    y = e.setdefault(f"{coarse}_only", {"first": r["first"], "last": r["last"], "values": 0})
                    y["first"], y["last"] = min(y["first"], r["first"]), max(y["last"], r["last"])
                    y["values"] += int(r["n"])
        if per_country:
            out[m] = per_country
    return out


def other_grain(store: Store, schema: dict, graph: str, geo_levels: list[str], other_levels: list[str],
                region_country: dict) -> dict:
    """Per non-geographic level: the observations per country that carry a NAMED member there.

    Countries record different levels of one dimension: in the occupation cuboid the US names individual
    occupations, Slovakia only minor groups and Turkey only major groups (the other levels hold empty
    placeholders). A filter on a level a country does not record would silently give it 0."""
    lv = schema["levels"]
    out: dict = {}
    for level in other_levels:
        per: dict = {}
        for g in geo_levels:
            for r in rows(store, f"""SELECT ?r (COUNT(?o) AS ?n) WHERE {{ GRAPH <{graph}> {{
                             ?o <{lv[level]['iri']}> ?m . ?m <{lv[level]['name_attr']}> ?mn . FILTER(?mn != "")
                             ?o <{lv[g]['iri']}> ?r . ?r <{lv[g]['name_attr']}> ?rn }} }} GROUP BY ?r"""):
                cn = region_country.get(r["r"])
                if cn:
                    per[cn] = per.get(cn, 0) + int(r["n"])
        out[level] = per
    return out


def attribute_dynamics(store: Store, schema: dict, graph: str, geo_levels: list[str], other_levels: list[str],
                       sample: int = 300_000) -> dict:
    """Is a non-geographic attribute FIXED per region (a county's urbanicity) or does it CHANGE over time
    (a region's daily temperature band)? Running totals can be split by a fixed attribute region by
    region, but by a changing one only after differencing day by day. Measured on a sample of
    observations: the most members one region carries."""
    lv = schema["levels"]
    out = {}
    for level in other_levels:
        most = 0
        for g in geo_levels:
            r = rows(store, f"""SELECT (MAX(?k) AS ?most) WHERE {{ {{ SELECT ?r (COUNT(DISTINCT ?m) AS ?k) WHERE {{
                        {{ SELECT ?o WHERE {{ GRAPH <{graph}> {{ ?o <{lv[level]['iri']}> ?any }} }} LIMIT {sample} }}
                        GRAPH <{graph}> {{ ?o <{lv[g]['iri']}> ?r ; <{lv[level]['iri']}> ?m .
                                          ?r <{lv[g]['name_attr']}> ?rn }} }} GROUP BY ?r }} }}""")[0]
            most = max(most, int(r["most"] or 0))
        out[level] = "fixed" if most <= 1 else "changes"
    return out


# --------------------------------------------------------------------------- assemble

def sync(store: Store, stats: dict, semantics: bool = True, regions_per_country: int = 3,
         log=print, facts_detail: bool = True) -> tuple[dict, dict]:
    t0 = time.perf_counter()
    schema = build_schema(read_tbox(store))
    levels = schema["levels"]
    log(f"  schema: {len(schema['datasets'])} datasets, {len(levels)} levels, {len(schema['measures'])} measures")
    mem = members(store, schema)
    log(f"  members: {len(mem):,} named level members")
    countries = sorted({e["name"] for e in mem.values() if e["level"] == "country"})
    loaded = graphs_by_dataset(stats)

    def country_of(iri: str) -> str | None:
        seen, e = 0, mem.get(iri)
        while e and seen < 6:
            if e["level"] == "country":
                return e["name"]
            e, seen = mem.get(e.get("parent")) if e.get("parent") else None, seen + 1
        return None
    region_country = {iri: country_of(iri) for iri, e in mem.items() if e["level"] in ("adm1", "adm2")}

    cuboids = {}
    for ds, st in sorted(schema["datasets"].items()):
        key = cuboid_key(ds)
        part = schema["cuboid_parts"].get(st, {"measures": set(), "levels": {}})
        g = loaded.get(ds)
        lvls = part["levels"]
        geo = [l for l in GEO_ORDER if l in lvls]
        tim = [l for l in TIME_ORDER if l in lvls]
        C = {"dataset": ds, "structure": st, "graph": g["graph"] if g else None, "folder": g["folder"] if g else None,
             "observations": g["observations"] if g else 0, "has_data": bool(g and g["observations"]),
             "measures": sorted(part["measures"]), "levels": lvls,
             "dimensions": sorted({levels[l].get("dimension") for l in lvls if l in levels and levels[l].get("dimension")}),
             "geo_levels": geo, "time_level": tim[0] if tim else None, "time_levels": tim,
             "other_levels": [l for l in lvls if l not in geo and l not in tim]}
        if C["has_data"]:
            log(f"  {key}: coverage ...")
            C["measure_fill"] = measure_fill(store, C["graph"], {m: schema["measures"][m] for m in C["measures"]})
            in_graph = sorted({e["name"] for e in mem.values() if e["level"] == "country" and C["folder"] in e["graphs"]})
            C["countries"] = country_coverage(store, schema, C["graph"], geo, in_graph) if geo else {}
            C["countries_with_data"] = sorted(c for c, v in C["countries"].items() if v)
            filled = [m for m in C["measures"] if C["measure_fill"][m]["filled"]]
            if tim:
                C["time_grains"] = time_grains(store, schema, C["graph"], tim)
                if facts_detail:
                    C["coverage"] = coverage(store, schema, C["graph"], geo, tim[0],
                                             {m: schema["measures"][m] for m in filled},
                                             C["time_grains"]["coarser_only"], region_country)
            if C["other_levels"] and geo:
                C["attribute_dynamics"] = attribute_dynamics(store, schema, C["graph"], geo, C["other_levels"])
                C["other_grain"] = other_grain(store, schema, C["graph"], geo, C["other_levels"], region_country)
            if semantics and C["time_level"] and geo and filled:
                log(f"  {key}: measure semantics ...")
                # value_layout: single / split / replicated (see value_layout). The query builder needs it.
                C["measure_semantics"], C["value_layout"] = measure_semantics(
                    store, schema, C["graph"], filled, C["time_level"], C["countries"], regions_per_country)
        cuboids[key] = C

    for L in levels.values():
        L["members"] = sum(1 for e in mem.values() if e["level"] == local(L["iri"]))
    catalog = {
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.perf_counter() - t0, 1),
        "source": {"mirror_triples": stats.get("total_triples"), "schema_graph": mcfg.SCHEMA_GRAPH},
        "notes": ["Analytical queries must run inside one cuboid's graph (members repeat per graph).",
                  "Member IRIs contain two '#': match them by name/ID literals, not as IRIs in query text.",
                  "Measures are strings, possibly empty: guard before xsd:decimal().",
                  "measure_semantics: 'cumulative' = running total (take the last value), "
                  "'per_period' = count per time member (sum over time)."],
        "repairs": schema["repairs"],
        "measures": schema["measures"], "dimensions": schema["dimensions"], "levels": levels,
        "countries": countries, "cuboids": cuboids,
    }
    index = {"generated": catalog["generated"],
             "members": [{"iri": iri, **{k: (sorted(v) if isinstance(v, set) else v) for k, v in e.items()}}
                         for iri, e in sorted(mem.items(), key=lambda kv: (kv[1]["level"], kv[1]["name"]))]}
    return catalog, index


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m backend.schema_sync")
    ap.add_argument("--no-semantics", action="store_true")
    ap.add_argument("--regions", type=int, default=3, help="regions sampled per country for measure semantics")
    ap.add_argument("--out", type=Path, default=CATALOG_PATH)
    ap.add_argument("--members-out", type=Path, default=MEMBER_INDEX_PATH)
    a = ap.parse_args(argv)
    store = make_store(timeout=3600)          # build time, offline: whole-cuboid scans are allowed to take minutes
    stats_file = mcfg.MIRROR_DIR / "load_stats.json"
    stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.exists() else {}
    catalog, index = sync(store, stats, semantics=not a.no_semantics, regions_per_country=a.regions)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(catalog, indent=1, ensure_ascii=False, default=sorted), encoding="utf-8")
    a.members_out.write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"  -> {a.out} ({catalog['seconds']} s), {a.members_out} ({len(index['members']):,} members)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
