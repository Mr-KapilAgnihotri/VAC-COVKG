"""
What CovKG holds, per data set and country: which measures, which period, at what geography, and what
each data set is split by. Read from data/catalog.json (generated from the data), never typed by hand.

Shown in the UI ("Which countries are in the data?") and served by GET /coverage.
"""
from __future__ import annotations

from backend.catalog import Catalog
from backend.query_builder import CUBOID_WORDS, LEVEL_NAMES, across_problem, level_words

TITLES = {"spatiotemporal": "Cases & deaths (core)", "weather": "Weather", "airpollution": "Air pollution",
          "urbanicity": "Urbanicity", "occupation": "Occupation", "ethnicity": "Race / ethnicity",
          "comorbidity": "Comorbidity", "placeofdeath": "Place of death", "vaccinehesitancy": "Vaccine hesitancy"}
CONTEXT = ("weather", "airpollution", "urbanicity")      # describe a region-day: can condition other data sets


def _period(e: dict) -> str:
    if e.get("first"):
        return f"{e['first']} to {e['last']}"
    y = e.get("year_only")
    return f"{y['first']} to {y['last']} (per year)" if y else ""


def rows(cat: Catalog) -> list[dict]:
    """One row per (data set, country)."""
    out = []
    for key in cat.cuboids_with_data():
        C = cat.cuboid(key)
        cov = C.get("coverage", {})
        split = ", ".join(dict.fromkeys(level_words(lv) for lv in C.get("other_levels", []))) or "place and time only"
        for country in C.get("countries_with_data", []):
            cases, deaths = cov.get("Confirmed", {}).get(country), cov.get("Deaths", {}).get(country)
            if not cases and not deaths:
                continue
            recorded = cat.recorded_levels(key, country)
            out.append({
                "data set": TITLES.get(key, key), "key": key, "country": country,
                "cases": _period(cases) if cases else "",
                "deaths": _period(deaths) if deaths else "",
                "geography": " / ".join(LEVEL_NAMES.get(g, g) for g in cat.grain(key, country)),
                "split by": ", ".join(level_words(lv) for lv in recorded) if recorded else split,
            })
    return out


def matrix(cat: Catalog) -> list[dict]:
    """Country x data set: 'cases + deaths' / 'cases' / 'deaths' / ''."""
    by_country: dict[str, dict] = {}
    for r in rows(cat):
        held = " + ".join(w for w, v in (("cases", r["cases"]), ("deaths", r["deaths"])) if v)
        by_country.setdefault(r["country"], {"country": r["country"]})[TITLES.get(r["key"], r["key"])] = held
    cols = [TITLES.get(k, k) for k in cat.cuboids_with_data()]
    out = []
    for c in sorted(by_country):
        row = {"country": c} | {col: by_country[c].get(col, "") for col in cols}
        row["data sets"] = sum(1 for col in cols if row[col])
        out.append(row)
    return out


def combinations(cat: Catalog) -> list[dict]:
    """Which data set can be conditioned on which context data set (same region and day), and for which
    countries both hold daily data."""
    def daily(key):
        return {c for m in cat.cuboid(key).get("coverage", {}).values() for c, e in m.items() if e.get("first")}
    out = []
    for main in cat.cuboids_with_data():
        for ctx in CONTEXT:
            if ctx == main or ctx not in cat.cuboids_with_data():
                continue
            problem = across_problem(cat, main, ctx, cat.cuboid(ctx)["other_levels"][0])
            both = sorted(daily(main) & daily(ctx))
            out.append({"data set": TITLES.get(main, main), "condition from": TITLES.get(ctx, ctx),
                        "possible": not problem and bool(both),
                        "countries": ", ".join(both) if not problem else "",
                        "why not": problem or ("" if both else f"no country has daily data in both"),
                        "example": (f"cases among engineers in Slovakia on hot days" if (main, ctx) == ("occupation", "weather")
                                    else "")})
    return out


def summary(cat: Catalog) -> dict:
    return {"rows": rows(cat), "matrix": matrix(cat), "combinations": combinations(cat),
            "words": {k: CUBOID_WORDS.get(k, k) for k in cat.cuboids_with_data()}}
