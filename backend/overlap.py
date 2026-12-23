"""
Overlapping categories (docs/DESIGN_V2.md §2.4). One COVID death can mention several conditions in the CDC
comorbidity data, so conditions are counts of MENTIONS, not parts of a whole:
  - never add conditions together (a "total" across them counts some deaths several times);
  - a share is "% of COVID deaths mentioning X", over a death count from a data set where every death is
    counted once: the CDC place-of-death data (same source family, one place per death).

detect()  runs once, after the data-quality audit (python -m mirror.audit), and stores per cuboid and level
          whether its categories overlap, by comparing their monthly sums with the reference death count.
guard()   rewrites plans before they run, so nothing adds overlapping categories together.
shares()  replaces part-of-whole shares by mention shares after they run.
"""
from __future__ import annotations

import copy
import dataclasses

import pandas as pd

from backend import query_builder as qb
from backend.catalog import Catalog

# Every death has ONE place of death: that data set counts each death once (and is CDC data, like comorbidity
# and ethnicity). Modelling choice, stated in every answer that uses it.
REFERENCE = {"Deaths": "placeofdeath"}
RATIO_OVERLAPPING = 1.05


def _levels(cat: Catalog, cuboid: str) -> list[str]:
    C = cat.cuboid(cuboid)
    out = []
    for o in C.get("other_levels", []):
        for lv in [o] + cat.ancestors(o):
            if lv not in out:
                out.append(lv)
    return out


def detect(cat: Catalog, store, log=print) -> dict:
    """{cuboid: {level: {"overlapping": bool, "median_ratio": r, "months": n, "reference": ref}}}."""
    out: dict = {}
    for measure, ref in REFERENCE.items():
        R = cat.cuboid(ref)
        for key in cat.cuboids_with_data():
            C = cat.cuboid(key)
            if key == ref or measure not in C.get("measures", []) or qb._layout(C) != "split":
                continue
            countries = sorted(set(C.get("coverage", {}).get(measure, {})) & set(R.get("coverage", {}).get(measure, {})))
            if not countries or C.get("time_level") != R.get("time_level"):
                continue
            grain = C["time_level"]
            for country in countries:
                ref_plan = qb.CubePlan(op="trend", cuboid=ref, measure=measure, filters={"country": [country]},
                                       time=qb.TimeSpec(grain=grain))
                base = qb.execute(ref_plan, store, cat).df.groupby("period")["value"].sum()
                for lv in _levels(cat, key):
                    p = qb.CubePlan(op="trend", cuboid=key, measure=measure, series_by=lv,
                                    filters={"country": [country]}, time=qb.TimeSpec(grain=grain))
                    try:
                        s = qb.execute(p, store, cat).df.groupby("period")["value"].sum()
                    except qb.PlanError:
                        continue
                    both = pd.DataFrame({"s": s, "b": base}).dropna()
                    both = both[both["b"] > 0]
                    if both.empty:
                        continue
                    ratio = float((both["s"] / both["b"]).median())
                    out.setdefault(key, {})[lv] = {"overlapping": ratio > RATIO_OVERLAPPING, "median_ratio": round(ratio, 3),
                                                   "months": int(len(both)), "reference": ref, "country": country}
                    log(f"  overlap {key}/{lv} ({country}): median sum/{ref} = {ratio:.2f} over {len(both)} periods")
    return out


def overlapping(cat: Catalog, cuboid: str, level: str | None) -> bool:
    if not level:
        return False
    e = ((cat.data.get("data_quality") or {}).get("overlap", {}).get(cuboid) or {}).get(level) or {}
    return bool(e.get("overlapping"))


def finest_overlapping(cat: Catalog, cuboid: str) -> str | None:
    lv = [x for x in cat.cuboid(cuboid).get("other_levels", []) if overlapping(cat, cuboid, x)]
    return lv[0] if lv else None


def guard(plans: list[qb.CubePlan], op: str, cat: Catalog, notes: list) -> tuple[list[qb.CubePlan], str]:
    """Rewrite plans that would add overlapping categories together. Returns (plans, the op to describe)."""
    out = []
    new_op = op
    for p in plans:
        lv = finest_overlapping(cat, p.cuboid)
        if not lv:
            out.append(p)
            continue
        cats = [x for x in [p.group_by, p.series_by] if overlapping(cat, p.cuboid, x)]
        chosen = [x for x in p.filters if overlapping(cat, p.cuboid, x)]
        if cats:                                       # already one row or line per condition: nothing is added
            out.append(p)
            continue
        if chosen and all(len(p.filters[x]) == 1 for x in chosen):
            out.append(p)                              # ONE condition: its mentions, nothing added
            continue
        q = copy.deepcopy(p)
        level = chosen[0] if chosen else lv
        if p.op == "trend":
            q = dataclasses.replace(q, series_by=level)
        else:
            q = dataclasses.replace(q, op="breakdown", group_by=level, top_n=None)
            new_op = "breakdown"
        notes.append(f"a death can mention several {qb.level_words(level)}s, so they are shown one by one, "
                     "never added together")
        out.append(q)
    return out, new_op


def shares(results: list, cat: Catalog, store) -> dict | None:
    """Mention shares for results split by an overlapping level: value / deaths in the reference data set for
    the same places and period. Returns facts about the denominator (or None if not applicable)."""
    info = None
    aux = []
    for r in results:
        p = r.plan
        if not overlapping(cat, p.cuboid, p.group_by) or r.df.empty:
            continue
        ref = REFERENCE.get(p.measure)
        geo = {k: v for k, v in p.filters.items() if k in qb.GEO}
        try:
            d = qb.execute(qb.CubePlan(op="rank", cuboid=ref, measure=p.measure, group_by="country", filters=geo,
                                       time=qb.TimeSpec(p.time.start, p.time.end)), store, cat)
            deaths = float(d.df["value"].sum())
            aux.append({"role": "denominator", "plan": d.plan, "countries": sorted(d.semantics),
                        "purpose": "denominator: all COVID deaths, same places and period",
                        "sparql": [x.sparql for x in d.parts], "data": d.df.to_dict("records")})
        except qb.PlanError:
            deaths = 0.0
        if deaths > 0:
            r.df["share"] = (r.df["value"] / deaths * 100).round(2)
        else:
            r.df["share"] = float("nan")
        r.caveats = [c for c in r.caveats if "do not add up" not in c]
        word = qb.level_words(p.group_by)
        # a standing caveat, shown whatever the narrator writes: the counts are MENTIONS, not causes
        r.caveats.insert(0, f"these are death certificates MENTIONING each {word}, not deaths caused by it; one death "
                            f"can mention several {word}s, so the counts must not be added together"
                            + (f" (shares are of all {deaths:,.0f} COVID deaths in the CDC place-of-death data)"
                               if deaths > 0 else ""))
        info = {"deaths": deaths, "reference": ref, "level": p.group_by,
                "over_100": [str(n) for n, v in zip(r.df["group"], r.df["value"]) if deaths and v > deaths], "aux": aux}
    return info
