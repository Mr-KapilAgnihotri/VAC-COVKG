"""
INDEPENDENT RECOMPUTE, on demand only (the Verify button, POST /verify, the tests); never part of answering.

    python -m backend.verify "How many deaths occurred in homelike environments in January 2021?"

The chatbot lets the SPARQL engine walk the hierarchies and add up. Here the same question is answered a
second way: a plain SELECT lists the raw records (no aggregation, none of the chatbot's query templates),
and places, categories, dates and arithmetic are worked out in Python. Equal numbers mean the templates did
what the plan says. It also counts the records: matched, used, and set aside with the reason, with samples.

What it cannot show: that the plan is what the user meant ("Understood as" is for that), or that CovKG's
values are right. It shares with the main path the catalog's description of each data set (running total or
daily count) and the audit's list of bad values.
"""
from __future__ import annotations

import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from backend import query_builder as qb
from backend.catalog import Catalog
from mirror.audit import QUALITY_GRAPH, QUALITY_NS

CHUNK = {"adm2": 150, "adm1": 60}
MON = {m: f"{i:02d}" for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), 1)}
SAMPLE = 5


class _Tree:
    """The member index as a tree: a member's ancestor at any level."""
    def __init__(self, cat: Catalog):
        self.by_iri = {m["iri"]: m for m in cat.members}

    def at(self, iri: str | None, level: str) -> dict | None:
        m = self.by_iri.get(iri)
        while m is not None and m["level"] != level:
            m = self.by_iri.get(m.get("parent"))
        return m

    def matches(self, iri, level, values) -> bool:
        m = self.at(iri, level)
        return m is not None and (m["name"] in values or m["iri"] in values)


def _iso(tn: str) -> str:
    """'21-Jan' -> '2021-01'; days and years stay."""
    m = re.fullmatch(r"(\d\d)-([A-Z][a-z]{2})", tn)
    return f"20{m[1]}-{MON[m[2]]}" if m else tn


def _records(store, cat: Catalog, tree: _Tree, cuboid: str, measure: str | None, geo: dict, countries: list[str],
             need: set[str], start: str, end: str, stats: dict) -> pd.DataFrame:
    """The raw records of one data set: o, region, t (ISO), raw, x_<level>..., why (quarantine reason), dropped.
    Records before `start` are included (running totals need them)."""
    C = cat.cuboid(cuboid)
    others = C["other_levels"]
    q = cat.quality(cuboid, measure, countries) if measure else {"drop_values": False, "quarantine": False}
    times = [(C["time_level"], "")] + [(lv, "-12-31") for lv in ((C.get("time_grains") or {}).get("coarser_only") or {})
                                       if lv == "year"]
    frames = []
    for g in C["geo_levels"]:
        if not need <= {g, *cat.ancestors(g)}:
            continue
        ids = [m["id"] for m in cat.members_of(g) if (tree.at(m["iri"], "country") or {}).get("name") in countries
               and all(tree.matches(m["iri"], lv, vals) for lv, vals in geo.items())]
        for tl, suffix in times:
            T = cat.level(tl)
            limit = f'FILTER(?tn <= "{end}")' if tl == "day" else ""

            def fetch(chunk: list[str]) -> list[pd.DataFrame]:
                query = (
                    "SELECT ?o ?region ?tn " + ("?raw " if measure else "") + " ".join(f"?x_{x}" for x in others)
                    + (" ?why" if q["quarantine"] else "") + (" ?dropped" if q["drop_values"] else "")
                    + f" WHERE {{ GRAPH <{C['graph']}> {{ VALUES ?rid {{ " + " ".join(f'"{i}"' for i in chunk) + " }\n"
                    f" ?region <{cat.level(g)['id_attr']}> ?rid . ?o <{cat.level(g)['iri']}> ?region ; "
                    f"<{T['iri']}> ?t . ?t <{T['name_attr']}> ?tn . {limit}"
                    + (f" ?o <{cat.measure(measure)['iri']}> ?raw . FILTER(?raw != \"\")" if measure else "")
                    + "".join(f" OPTIONAL {{ ?o <{cat.level(x)['iri']}> ?x_{x} }}" for x in others) + " }"
                    + (f" OPTIONAL {{ GRAPH <{QUALITY_GRAPH}> {{ ?o <{QUALITY_NS}quarantined{measure}> ?why }} }}" if q["quarantine"] else "")
                    + (f" OPTIONAL {{ GRAPH <{QUALITY_GRAPH}> {{ ?o <{QUALITY_NS}drop{measure}> ?dropped }} FILTER(?dropped = ?raw) }}"
                       if q["drop_values"] else "") + " }")
                try:
                    r = store.select(query, types={"tn": "string", "raw": "string"})
                except Exception as e:  # noqa: BLE001  too many rows for one query: halve it
                    if "rows" not in str(e) or len(chunk) < 2:
                        raise
                    return fetch(chunk[:len(chunk) // 2]) + fetch(chunk[len(chunk) // 2:])
                if r.df.empty:
                    return []
                d = r.df.astype(object).where(r.df.notna(), None)
                d["t"] = [_iso(str(x)) + suffix for x in d["tn"]]
                d["coarse"] = bool(suffix)
                return [d]
            size = CHUNK.get(g, 60)
            chunks = [ids[i:i + size] for i in range(0, len(ids), size)]
            stats["queries"] += len(chunks)
            with ThreadPoolExecutor(2) as pool:            # the local store runs two queries at a time
                for part in pool.map(fetch, chunks):
                    frames += part
    if not frames:
        return pd.DataFrame(columns=["o", "region", "t", "raw", "coarse", "why", "dropped", *[f"x_{x}" for x in others]])
    df = pd.concat(frames, ignore_index=True)
    for c in ("raw", "why", "dropped", *[f"x_{x}" for x in others]):
        if c not in df:
            df[c] = None
    n = len(end if C["time_level"] == "day" else end[:7] if C["time_level"] == "month" else end[:4])
    return df[df["t"] <= end[:n]].drop_duplicates(["o", "region", "t", "raw", *[f"x_{x}" for x in others]])


def _member_at(df: pd.DataFrame, cat: Catalog, tree: _Tree, cuboid: str, level: str) -> pd.Series:
    """Each record's category at `level`: its finest named member that rolls up to it."""
    bases = sorted((b for b in cat.cuboid(cuboid)["other_levels"] if level in [b, *cat.ancestors(b)]),
                   key=lambda b: -len(cat.ancestors(b)))
    out = pd.Series([None] * len(df), index=df.index, dtype=object)
    for b in bases:
        found = {x: (tree.at(x, level) or {}).get("iri") for x in df[f"x_{b}"].dropna().unique()}
        out = out.where(out.notna(), df[f"x_{b}"].map(found))
    return out


def _inside(df: pd.DataFrame, start: str) -> pd.Series:
    """Records in the window; a yearly figure counts only if its whole year is inside."""
    begin = df["t"].where(~df["coarse"].astype(bool), df["t"].str[:4] + "-01-01")
    return pd.Series([b >= start[:len(b)] for b in begin], index=df.index, dtype=bool)


def recompute(plan: qb.CubePlan, store, cat: Catalog, listed: dict | None = None) -> tuple[dict, dict]:
    """({group key or (bucket, series): value}, record statistics) for one plan. `listed` keeps the raw records
    read so far: the plans of one answer often need the same ones."""
    listed = {} if listed is None else listed
    plan = qb.validate(plan, cat)
    parts, _, _ = qb.build(plan, cat)              # which countries, and how each stores its values
    tree, C = _Tree(cat), cat.cuboid(plan.cuboid)
    geo = {k: v for k, v in plan.filters.items() if k in qb.GEO}
    attr = {k: v for k, v in plan.filters.items() if k not in qb.GEO}
    from_other = {x["level"] for x in plan.across if x.get("group")}
    key_level = plan.series_by if plan.op == "trend" else plan.group_by
    need = {"country"} | {x for x in (key_level, *geo) if x in qb.GEO}
    start, end = plan.time.start, plan.time.end
    stats = {"queries": 0, "records_matched": 0, "records_used": 0, "set_aside": {}, "values_dropped": 0,
             "first": None, "last": None, "sample": []}
    out: dict = {}
    for part in parts:
        same = repr((plan.cuboid, plan.measure, sorted(geo.items()), part.countries, sorted(need), end))
        if same not in listed:
            listed[same] = _records(store, cat, tree, plan.cuboid, plan.measure, geo, part.countries, need, start, end, stats)
        df = listed[same].copy()
        if df.empty:
            continue
        df["v"] = df["raw"].astype(float)
        ok = pd.Series(True, index=df.index)
        for lv, vals in attr.items():
            m = _member_at(df, cat, tree, plan.cuboid, lv)
            ok &= m.map({x: tree.matches(x, lv, vals) for x in m.dropna().unique()}).fillna(False).astype(bool)
        other_key = None
        for x in plan.across:                      # the class each region had that day, from the other data set
            B = _records(store, cat, tree, x["cuboid"], None, geo, part.countries, {"country"}, start, end, stats)
            m = _member_at(B, cat, tree, x["cuboid"], x["level"])
            B = B.assign(cls=m.map(lambda i: tree.by_iri[i]["name"] if i in tree.by_iri else None)).dropna(subset=["cls"])
            if x.get("values"):
                B = B[B["cls"].isin(x["values"])]
            days = B.groupby(["region", "t"])["cls"].min()
            cls = pd.Series(list(zip(df["region"], df["t"])), index=df.index).map(days)
            ok &= cls.notna()
            if x.get("group"):
                other_key = cls
        if key_level in from_other:
            key = other_key
        elif key_level is None:
            key = pd.Series("", index=df.index)
        elif key_level in qb.GEO:
            key = df["region"].map({r: (tree.at(r, key_level) or {}).get("iri") for r in df["region"].unique()})
        else:
            key = _member_at(df, cat, tree, plan.cuboid, key_level)
        df = df.assign(key=key, ok=ok & key.notna(), inside=_inside(df, start))

        # ---- the records behind the answer, before anything is set aside
        seen = df[df["ok"] & df["inside"]]
        bad = df["why"].notna()
        good = df[~bad & df["dropped"].isna()]
        stats["records_matched"] += seen["o"].nunique()
        stats["records_used"] += good[good["ok"] & good["inside"]]["o"].nunique()
        stats["values_dropped"] += int((seen["dropped"].notna() & seen["why"].isna()).sum())
        for why, n in seen[seen["why"].notna()].groupby("why")["o"].nunique().items():
            stats["set_aside"][str(why)] = stats["set_aside"].get(str(why), 0) + int(n)
        if len(seen):
            stats["first"] = min(filter(None, (stats["first"], seen["t"].min())))
            stats["last"] = max(filter(None, (stats["last"], seen["t"].max())))
        total_rule = cat.quality(plan.cuboid, plan.measure, part.countries)["rule"] == "max_is_total"
        shown = good[good["ok"] & good["inside"]]
        order = shown.groupby("o")["v"].max().sort_values(ascending=False).index[:SAMPLE - len(stats["sample"])]
        for o in order:
            g = shown[shown["o"] == o]
            vals = sorted(g["v"].tolist())
            stats["sample"].append({"record": o, "region": (tree.by_iri.get(g["region"].iloc[0]) or {}).get("name"),
                                    "time": g["t"].iloc[0], "values": vals, "used": max(vals) if total_rule or len(vals) == 1 else sum(vals)})

        # ---- the arithmetic
        if total_rule:
            good = good.groupby(["o", "region", "t", "key", "ok", "inside"], as_index=False, dropna=False)["v"].max()
        if part.semantics == "per_period":
            use = good[good["ok"] & good["inside"]]
            if qb._layout(C) == "replicated":      # the same count is repeated per category of a region-day
                use = use.groupby(["key", "region", "t"], as_index=False)["v"].max()
            new = use[["key", "t", "v"]]
        else:
            if part.semantics == "cumulative_daily":
                base = good.groupby(["region", "t"], as_index=False)["v"].max()
                series = ["region"]
            else:
                split = [f"x_{x}" for x in C["other_levels"]] if qb._layout(C) == "split" else []
                use = good[good["ok"]].copy()
                use[split] = use[split].fillna("")
                series = ["key", "region", *split]
                base = use.groupby([*series, "t"], as_index=False)["v"].max()
            base = base.sort_values([*series, "t"])
            base["v"] = base.groupby(series)["v"].diff().fillna(base["v"])       # the first value counts from zero
            base = base[base["t"] >= start[:len(base["t"].iloc[0])]] if len(base) else base
            if part.semantics == "cumulative_daily":
                base["v"] = base["v"].clip(lower=0)
                days = df[df["ok"]][["region", "t", "key"]].drop_duplicates()
                base = base.merge(days, on=["region", "t"])
            new = base[["key", "t", "v"]]
        if plan.op == "trend":
            n = {"day": 10, "month": 7, "year": 4}[plan.time.grain]
            groups = new.assign(b=new["t"].str[:n]).groupby(["b", "key"])["v"].sum()
        else:
            groups = new.groupby("key")["v"].sum()
        for k, v in groups.items():
            out[k] = out.get(k, 0.0) + float(v)
    return out, stats


def _compare(plan: qb.CubePlan, rows: list[dict], got: dict, cat: Catalog) -> list[dict]:
    """[{what, answer, recomputed}] for every row that differs."""
    tree = _Tree(cat)
    diff = []
    if plan.op == "trend":
        names = {}
        for (b, k), v in got.items():
            label = qb.display_name(tree.by_iri[k]["name"]) if k in tree.by_iri else "all"
            names[(b, label)] = names.get((b, label), 0.0) + v
        left = set(names)
        for r in rows:
            b, label = _iso(str(r["bucket"])), str(r["series"])
            if (b, label) not in names:                          # "Logan County (Ohio)": labelled with its state
                label = re.sub(r" \([^()]+\)$", "", label)
            left.discard((b, label))
            v = names.get((b, label), 0.0)
            if abs(v - float(r["value"])) > 1e-6:
                diff.append({"what": f"{r['series']} {r['bucket']}", "answer": float(r["value"]), "recomputed": v})
        return diff + [{"what": f"{k} {b}", "answer": None, "recomputed": names[(b, k)]} for b, k in sorted(left)
                       if abs(names[(b, k)]) > 1e-6]
    for r in rows:
        v = got.get(r["iri"], 0.0)
        if abs(v - float(r["value"])) > 1e-6:
            diff.append({"what": r["group"], "answer": float(r["value"]), "recomputed": v})
    # groups the answer does not show: with "top N" none may beat the ones shown, else none may hold a value
    shown = {r["iri"] for r in rows}
    cut = bool(plan.top_n) and len(rows) >= plan.top_n
    worst = float(rows[-1]["value"]) if rows else 0.0
    for k, v in got.items():
        wrong = (v > worst + 1e-6 if plan.order == "desc" else v < worst - 1e-6) if cut else abs(v) > 1e-6
        if k not in shown and wrong:
            diff.append({"what": (tree.by_iri.get(k) or {"name": k or "total"})["name"], "answer": None, "recomputed": v})
    return diff


def verify(plans: list[dict], data: list[list[dict]], store, cat: Catalog) -> dict:
    """Recompute every plan of an answer and compare it with the rows the answer was built from."""
    t0 = time.perf_counter()
    out, listed = [], {}
    for p, rows in zip(plans, data):
        plan = qb.CubePlan.from_dict(p)
        got, stats = recompute(plan, store, cat, listed)
        diff = _compare(plan, rows, got, cat)
        out.append({"data_set": plan.cuboid, "measure": plan.measure, "values_compared": len(rows), "matched": not diff,
                    "differences": diff[:10], **stats})
    return {"matched": bool(out) and all(x["matched"] for x in out), "seconds": round(time.perf_counter() - t0, 1),
            "method": "raw records listed with a plain SPARQL SELECT, then filtered and added up in Python",
            "results": out}


WHY = {"R1": "a value that cannot be told from a copied one", "R3": "a running total that falls"}


def result_lines(v: dict) -> list[str]:
    """Plain-English lines for the UI and the command line."""
    n = sum(r["values_compared"] for r in v["results"])
    lines = [f"**Recomputed and matched**: {n} value{'s' if n != 1 else ''} worked out again from the raw records, all equal."
             if v["matched"] else "**The recomputed values differ.** Treat this answer with care:"]
    from backend.provenance import TITLES
    for r in v["results"]:
        aside = sum(r["set_aside"].values())
        lines.append(f"CovKG {TITLES.get(r['data_set'], r['data_set'])}: {r['records_matched']:,} records match, "
                     f"{r['records_used']:,} used" + (f", {aside:,} set aside ({'; '.join(sorted({WHY.get(w[:2], w) for w in r['set_aside']}))})" if aside else "")
                     + (f", {r['values_dropped']:,} copied values skipped" if r["values_dropped"] else "")
                     + (f"; dated {r['first']} to {r['last']}" if r["first"] else ""))
        for d in r["differences"]:
            lines.append(f"{d['what']}: answer {'not shown' if d['answer'] is None else format(d['answer'], ',.0f')}, "
                         f"recomputed {d['recomputed']:,.0f}")
    return lines


def main() -> int:
    from backend.answer import Assistant
    from store.engine import get_store
    bot = Assistant(get_store())
    a = bot.ask(" ".join(sys.argv[1:]))
    print(a.text, "\n")
    ticket = a.provenance.get("verify")
    if not ticket:
        print("No data was queried for this answer, so there is nothing to recompute.")
        return 0
    v = verify(ticket["plans"], ticket["data"], bot.store, bot.cat)
    print("\n".join(result_lines(v)).replace("**", ""), f"\n({v['seconds']} s)")
    return 0 if v["matched"] else 1


if __name__ == "__main__":
    sys.exit(main())
