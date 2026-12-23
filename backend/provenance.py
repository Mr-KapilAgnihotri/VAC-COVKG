"""
PROVENANCE (phase D.5): where every number of an answer comes from, built by code from what actually ran.

attach(answer, u, results, cat, store) adds `answer.provenance` and the [1] [2] markers. The LLM writes none
of it. The object, version 1 (part of the /ask response):

  understood_as  the interpretation in plain words: right sources do not help if the question was misread
  sources        numbered: CovKG data sets (named graph, dump file, date, SHA-256), Wikidata, the catalog;
                 each with its role and the period asked and used
  calculations   formula, numerator, denominator and result of every derived number shown
  method         how the counts themselves were obtained (daily counts, differences of running totals)
  rules          data-quality rules that touched this answer, each with the reason it is right
  left_out       countries and records not counted, with the reason
  entities       matched places and categories: CovKG IRI and CovKG's own outside links
  execution      engine, query time, cache, template fingerprint
  queries        purpose and source of each entry of answer.sparql
  checks         what was checked, passed or not
  verify         the plans to recompute (backend/verify.py, on demand only)

Later phases fill the same object: B the endpoint identity and a run link, C the table a value was read from
(with the graph and query that built it), E further numbered sources.

Fail closed: a sentence stating a data value that matches no computed fact is withheld (see grounding.py for
what counts as a data value: years, "top 10" and COVID-19 do not).
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

from backend import grounding
from backend import query_builder as qb
from backend.config import DATA_DIR

VERSION = 1
PAPER = "Deb Nath et al., CovKG, IJIMDI 5 (2025) 100325"
TITLES = {"spatiotemporal": "Cases and deaths", "comorbidity": "Comorbidity", "ethnicity": "Race and ethnicity",
          "occupation": "Occupation", "placeofdeath": "Place of death", "urbanicity": "Urbanicity",
          "weather": "Weather", "airpollution": "Air pollution", "vaccinehesitancy": "Vaccine hesitancy"}
RULES = {
    "max_is_total": ("Largest value per record",
                     "Each comorbidity record lists the CDC's age-group counts together with their all-ages total, "
                     "without labels. The largest value is taken as that total: in all {records:,} records with several values "
                     "it is at least the sum of the others, so adding them would count people twice."),
    "contaminated": ("Copied values dropped",
                     "Some records also carry a value copied from the {source} data for the same region and day; "
                     "that value is skipped."),
    "quarantine": ("Garbled values set aside",
                   "A running total can never fall. Values that break this (corrupt first days, or errors revised "
                   "later) are not used, and the period is reported as missing, not as zero."),
}
METHOD = {
    "per_period": "The {m} CovKG reports for each {t} are added up over the period.",
    "cumulative": "CovKG stores running totals here. New {m} = the running total on the last {t} with data in the "
                  "period minus the one before the period starts, per region, then added up.",
    "cumulative_daily": "CovKG stores running totals here. Each region's new {m} per {t} are the difference from the "
                        "{t} before; only {t}s matching the condition are added up.",
}


@lru_cache(maxsize=4)
def _read(name: str) -> dict:
    p = DATA_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


@lru_cache(maxsize=1)
def template_version() -> str:
    """Fingerprint of the code that writes the SPARQL: the same version writes the same query."""
    code = Path(qb.__file__).read_text(encoding="utf-8")
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:12]


def _day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d.day} {d.strftime('%b %Y')}"


def _month(iso: str) -> str:
    return date.fromisoformat(iso[:7] + "-01").strftime("%b %Y")


def _span(a: str, b: str) -> str:
    fmt = _month if len(a) == 7 else (lambda x: x) if len(a) == 4 else _day
    return fmt(a) if a == b else f"{fmt(a)} to {fmt(b)}"


def _http_date(s: str | None) -> str | None:
    try:
        d = datetime.strptime(s or "", "%a, %d %b %Y %H:%M:%S %Z")
        return f"{d.day} {d.strftime('%b %Y')}"
    except ValueError:
        return None


def period_used(cat, plan: qb.CubePlan, countries: list[str]) -> dict[str, str]:
    """{country: the part of the asked window its usable data covers}, at the data's own time step."""
    cov = cat.cuboid(plan.cuboid).get("coverage", {}).get(plan.measure, {})
    out = {}
    for c in countries:
        e = cov.get(c) or {}
        if e.get("first"):
            first, last = str(cat.usable_from(plan.cuboid, plan.measure, c) or e["first"]), str(e["last"])
        elif e.get("year_only"):
            first, last = str(e["year_only"]["first"]), str(e["year_only"]["last"])
        else:
            continue
        n = len(first)
        a, b = max(first, plan.time.start[:n]), min(last[:n], plan.time.end[:n])
        out[c] = _span(a, b) if a <= b else "no usable data in this period"
    return out


def _period_text(used: dict[str, str]) -> str:
    if len(set(used.values())) == 1:
        return next(iter(used.values()))
    items = [f"{c}: {p}" for c, p in used.items()]
    return "; ".join(items[:4]) + (f"; {len(items) - 4} more countries" if len(items) > 4 else "")


def understood_as(u, a, countries: list[str] = ()) -> str:
    """'deaths · Texas · January 2021 · by disease subtype': the reading of the question, from the plan that ran."""
    from backend.answer import _window, level_label
    s, js = u.slots, u.slots.get("llm_plan") or {}
    bits = []
    m = s.get("measures") or s.get("measure") or js.get("measure")
    m = m if isinstance(m, list) else [m]
    ratio = s.get("ratio")
    bits.append("share of survey respondents" if ratio else
                " and ".join({"Confirmed": "cases", "Deaths": "deaths", "both": "cases and deaths"}.get(x, "") for x in m if x))
    data = list(dict.fromkeys(c for p in a.plans for c in (p["cuboid"], *[x["cuboid"] for x in p.get("across") or []]))) \
        or s.get("datasets") or js.get("datasets") or [s.get("cuboid")]
    if data and data != ["spatiotemporal"]:
        bits.append(" + ".join(TITLES.get(d, str(d)).lower() for d in data if d) + " data")
    if "places" in s:                                # resolved: only places that were really used
        where = ", ".join(p["name"] for p in s["places"] or [])
        bits.append(where or (", ".join(countries) if len(countries) == 1 else "every country with this data" if countries
                              else ""))
    else:                                            # refused before the places were resolved
        bits.append(", ".join(js.get("places") or []))
    names = [x["name"] for x in s.get("members") or []] or list(js.get("members") or [])
    names += [str(v) for x in s.get("across") or [] for v in x.get("values") or []] if s.get("members") else []
    names = list(dict.fromkeys(qb.display_name(n) for n in names))
    bits.append(", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else ""))
    if a.plans:
        bits.append(_window(qb.CubePlan.from_dict(a.plans[0])))
        g = a.plans[0].get("group_by") or a.plans[0].get("series_by")
        if g and u.op not in ("total",):
            bits.append("by " + level_label(g))
        if a.plans[0]["op"] == "trend":
            bits.append("per " + str(a.plans[0]["time"]["grain"]))
        if a.plans[0].get("top_n"):
            n = a.plans[0]["top_n"]
            lowest = a.plans[0].get("order") == "asc"
            bits.append(("lowest" if lowest else "highest") + (f" {n}" if n > 1 else ""))
    elif js.get("start"):
        bits.append(_window(qb.CubePlan(op="rank", time=qb.TimeSpec(js["start"], js.get("end") or js["start"]))))
    return " · ".join(b for b in bits if b)


class _Builder:
    def __init__(self, cat):
        self.cat, self.sources, self.graphs = cat, [], _read("dump_fingerprints.json").get("graphs", {})

    def covkg(self, cuboid: str, role: str, plan: qb.CubePlan | None = None, countries: list[str] = ()) -> int:
        from backend.answer import _window
        hit = next((s for s in self.sources if s.get("cuboid") == cuboid), None)
        if hit is None:
            graph = self.cat.cuboid(cuboid)["graph"]
            f = self.graphs.get(graph, {})
            hit = {"id": len(self.sources) + 1, "kind": "covkg", "cuboid": cuboid,
                   "title": f"CovKG {TITLES.get(cuboid, cuboid)}", "roles": [], "named_graph": graph,
                   "dump_file": f.get("file"), "dump_url": f.get("url"), "dump_date": _http_date(f.get("last_modified")),
                   "dump_bytes": f.get("bytes"), "sha256": f.get("sha256"),
                   "countries": [], "period_asked": None, "period_used": {}}
            self.sources.append(hit)
        if role not in hit["roles"]:
            hit["roles"].append(role)
        if plan is not None:
            hit["period_asked"] = hit["period_asked"] or _window(plan)
            hit["period_used"].update(period_used(self.cat, plan, list(countries)))
            hit["countries"] = sorted(set(hit["countries"]) | set(countries))
        return hit["id"]

    def other(self, kind: str, title: str, role: str, **kw) -> int:
        self.sources.append({"id": len(self.sources) + 1, "kind": kind, "title": title, "roles": [role], **kw})
        return self.sources[-1]["id"]


def _rules(cat, plans: list[tuple[qb.CubePlan, list[str]]]) -> list[dict]:
    out, seen = [], set()
    for p, countries in plans:
        q = cat.quality(p.cuboid, p.measure, countries)
        info = ((cat.data.get("data_quality") or {}).get("multiplicity", {}).get(p.cuboid) or {}).get(p.measure) or {}
        for rid, on in (("max_is_total", q["rule"] == "max_is_total"), ("contaminated", q["drop_values"]),
                        ("quarantine", q["quarantine"])):
            if on and (rid, p.cuboid) not in seen:
                seen.add((rid, p.cuboid))
                title, why = RULES[rid]
                out.append({"id": rid, "title": title, "data_set": f"CovKG {TITLES.get(p.cuboid, p.cuboid)}",
                            "why": why.format(records=info.get("records") or 0,
                                              source=TITLES.get(info.get("source"), "another").lower())})
    return out


def _entities(cat, u, results: list) -> list[dict]:
    """The members the plan used and the top of what it returned, with CovKG's IRIs and outside links."""
    links, out, seen = _read("member_links.json"), [], set()

    def add(level, name, iri, role):
        if iri and iri not in seen:
            seen.add(iri)
            out.append({"role": role, "name": qb.display_name(name), "level": qb.level_words(level)
                        if level not in qb.GEO else qb.LEVEL_NAMES.get(level, level), "iri": iri,
                        "links": links.get(iri, {})})

    def iris(level, values):
        for m in cat.members_of(level):
            if m["name"] in values or m["iri"] in values:
                yield m
    for p in u.slots.get("places") or []:
        add(p["level"], p["name"], p.get("iri") or next((m["iri"] for m in iris(p["level"], [p["name"]])), None), "asked")
    for r in results:
        for lv, vals in r.plan.filters.items():
            for m in iris(lv, vals):
                add(lv, m["name"], m["iri"], "asked")
        for x in r.plan.across:
            for m in iris(x["level"], x.get("values") or []):
                add(x["level"], m["name"], m["iri"], "asked")
    for r in results:
        if r.plan.group_by and "iri" in r.df:
            for _, row in r.df.head(15).iterrows():
                add(r.plan.group_by, row["group"], row["iri"] if str(row["iri"]).startswith("http") else None, "in the result")
    return out


def _calculations(facts: dict, results: list, main: tuple, ref: tuple, wiki: tuple, u) -> list[dict]:
    """Formula with its operands for every derived number (a share, a percentage, a remainder)."""
    out = []

    def add(label, formula, num, num_is, den, den_is, result, sources):
        out.append({"label": label, "formula": formula, "numerator": num, "numerator_is": num_is, "denominator": den,
                    "denominator_is": den_is, "result": result, "unit": "%", "sources": list(sources)})
    mw = facts.get("measure") or ("deaths" if u.slots.get("measure") == "Deaths" else "cases")
    if u.slots.get("ratio"):
        said = " or ".join(f'"{x}"' for x in facts.get("answers") or [])
        for i in facts.get("items") or []:
            add(i["name"], "respondents giving the answer ÷ all respondents who answered × 100", i["answered_hesitant"],
                f"answered {said}", i["respondents"], 'gave any answer ("did not respond" is not counted)',
                i["share_percent"], main)
        for i in facts.get("series") or []:
            n = round(i["share_percent"] * i["respondents"] / 100)
            add(" ".join(str(i[k]) for k in ("series", "period") if k in i),
                "respondents giving the answer ÷ all respondents who answered × 100", n, f"answered {said}",
                i["respondents"], 'gave any answer ("did not respond" is not counted)', i["share_percent"], main)
        return out
    m = facts.get("mentions")
    whole = next((r.total for r in results if r.total), None)
    for i in facts.get("items") or []:
        if "share_percent" not in i:
            continue
        if m:
            add(i["name"], "death records mentioning the condition ÷ all COVID deaths × 100", i["value"],
                "death records mentioning it", m["covid_deaths"], "COVID deaths, same places and period",
                i["share_percent"], main + ref)
        elif whole:
            add(i["name"], f"{mw} in the group ÷ {mw} in all groups × 100", i["value"], f"{mw} in this group",
                whole, f"{mw} in all groups", i["share_percent"], main)
    return out


def _source_lookup(main: tuple, ref: tuple, wiki: tuple, mentions: bool):
    """Fact key -> the numbered sources behind it (what the [1] [2] markers show)."""
    def of(key: str, path: str) -> tuple:
        if key.startswith("population") or "population" in path.rsplit(".", 1)[-1]:
            return wiki
        if key == "covid_deaths":
            return ref
        if key == "share_percent" and mentions:
            return main + ref
        return main
    return of


def attach(a, u, results: list, cat, store, question: str) -> None:
    """Fill a.provenance; add markers when several sources are used; withhold unsourced sentences."""
    b = _Builder(cat)
    aux = u.slots.get("aux") or []
    checks: list[dict] = []
    if not results:
        _without_data(a, u, b, cat)
        a.provenance = _pack(a, u, b, cat, store, [], [], [], [], checks, [], results)
        return
    # by country: only the countries the answer shows (the others had nothing that matched)
    shown = lambda r: sorted(set(r.semantics) & set(r.df["group"])) if r.plan.group_by == "country" and len(r.df) \
        else sorted(r.semantics)                                                         # noqa: E731
    used = [(r.plan, shown(r)) for r in results]
    main = []
    for r in results:
        mw = "deaths" if r.plan.measure == "Deaths" else "cases"
        role = "survey answers" if u.slots.get("ratio") else mw
        main.append(b.covkg(r.plan.cuboid, role, r.plan, shown(r)))
        for x in r.plan.across:
            main.append(b.covkg(x["cuboid"], "condition: " + ", ".join(x.get("values") or [qb.level_words(x["level"])]),
                                None, ()))
    main = tuple(dict.fromkeys(main))
    ref = ()
    for x in aux:
        if x["role"] == "denominator":
            ref = (b.covkg(x["plan"].cuboid, "denominator: all COVID deaths", x["plan"], x["countries"]),)
            used.append((x["plan"], x["countries"]))
    facts_all = [f for f in (a.facts.get("cases"), a.facts.get("deaths")) if isinstance(f, dict)] or [a.facts]
    wiki = ()
    if any("population" in i for f in facts_all for i in f.get("items") or []):
        pop = _read("population.json")
        wiki = (b.other("wikidata", "Wikidata", "population", property="P1082 (population)",
                        retrieved=_day(str(pop["generated"])[:10]) if pop.get("generated") else None,
                        url="https://www.wikidata.org/wiki/Property:P1082"),)
    mentions = any(f.get("mentions") for f in facts_all)
    calcs = [c for f in facts_all for c in _calculations(f, results, main, ref, wiki, u)]

    # ---- fail closed: every data value of the final text must be a fact with a source
    index = grounding.facts_index(a.facts, _source_lookup(main, ref, wiki, mentions))
    for c in calcs:
        for v in (c["numerator"], c["denominator"]):
            if v is not None:
                index.append(grounding.Fact(abs(float(v)), "calculation", c["label"], tuple(c["sources"])))
    extra = question + " " + a.chart_title
    kept, withheld = [], []
    for s in grounding.sentences(a.text):
        (withheld if grounding.trace(s, index, extra)[1] else kept).append(s)
    if withheld:
        a.text = "".join(kept).strip() or "The computed values are in the table; the sentence describing them could not be verified."
        a.caveats.append("a sentence was withheld because a number in it could not be traced to the data")
    n = len(grounding.trace(a.text, index, extra)[0])
    checks.append({"name": "Every number in the text traced to a computed value", "passed": not withheld,
                   "detail": f"{n} value{'s' if n != 1 else ''} traced" + (f", {len(withheld)} sentence(s) withheld" if withheld else "")})
    swapped = grounding.swapped_values(a.text, index)
    checks.append({"name": "Each number belongs to the place or category it is written next to", "passed": not swapped,
                   "detail": "" if not swapped else "check: " + ", ".join(swapped)})
    if len(b.sources) > 1:
        a.text = grounding.with_markers(a.text, index, extra)

    method = []
    for r in results:
        t = cat.cuboid(r.plan.cuboid)["time_level"]
        for part in r.parts:
            cov = cat.cuboid(r.plan.cuboid).get("coverage", {}).get(r.plan.measure, {})
            yearly = all(not cov.get(c, {}).get("first") and cov.get(c, {}).get("year_only") for c in part.countries)
            what = "survey answers" if u.slots.get("ratio") else "deaths" if r.plan.measure == "Deaths" else "cases"
            method.append({"countries": part.countries, "text": METHOD[part.semantics].format(
                m=what, t="year" if yearly else t)})
    method = [m for i, m in enumerate(method) if m["text"] not in [x["text"] for x in method[:i]]]
    left_out = [u.slots["scope_note"]] if u.slots.get("scope_note") else [
        c for c in a.caveats if c.startswith("left out") or "holds no" in c or "recorded with no" in c]
    a.sparql += [q for x in aux for q in x["sparql"]]
    a.provenance = _pack(a, u, b, cat, store, calcs, method, _rules(cat, used), left_out, checks, aux, results)


def _without_data(a, u, b: _Builder, cat) -> None:
    """A refusal or a coverage answer: no data was queried; it rests on the catalog of what CovKG holds."""
    if u.op in ("help", "explain"):
        return
    b.other("catalog", "CovKG catalog of coverage", "what data exists", file="data/catalog.json",
            generated=str(cat.data.get("generated") or "")[:10] or None)


def _pack(a, u, b: _Builder, cat, store, calcs, method, rules, left_out, checks, aux, results) -> dict:
    for s in b.sources:
        if s.get("period_used"):
            s["period_used_text"] = _period_text(s["period_used"])
    queries = []
    for r in results:
        sid = next(s["id"] for s in b.sources if s.get("cuboid") == r.plan.cuboid)
        for p in r.parts:
            what = "deaths" if r.plan.measure == "Deaths" else "cases"
            queries.append({"source": sid, "purpose": f"{what}: {', '.join(p.countries[:4])}"
                            + (f" and {len(p.countries) - 4} more" if len(p.countries) > 4 else "")})
            if p.sparql_attr:
                queries.append({"source": sid, "purpose": "regions and days matching the condition"})
    for x in aux:
        sid = next((s["id"] for s in b.sources if s.get("cuboid") == x["plan"].cuboid), None)
        queries += [{"source": sid, "purpose": x["purpose"]} for _ in x["sparql"]]
    local = store.source == "mirror"
    return {
        "version": VERSION, "status": "refused" if a.clarification else "answered",
        "understood_as": understood_as(u, a, b.sources[0].get("countries") or [] if b.sources else []) if u.op not in ("help", "explain") else "",
        "sources": b.sources, "calculations": calcs, "method": method, "rules": rules, "left_out": left_out,
        "entities": _entities(cat, u, results) if u.op not in ("help", "explain") else [],
        "execution": {"queried": bool(results), "engine": store.source,
                      "engine_text": "local copy of CovKG (pyoxigraph)" if local else "remote SPARQL endpoint",
                      "query_seconds": a.query_seconds, "cached": a.cached, "templates": template_version(),
                      "post_processing": "Python (backend/query_builder.py, backend/answer.py)"},
        "queries": queries, "checks": checks,
        "verify": {"plans": a.plans + [x["plan"].to_dict() for x in aux],
                   "data": a.data + [x["data"] for x in aux]} if results else None,
        "references": {"paper": PAPER, "dumps": _read("dump_fingerprints.json").get("site")},
    }


def summary_lines(p: dict) -> list[str]:
    """The compact Sources block (UI and PDF): plain English, no IRIs, no SPARQL."""
    out = []
    for s in p.get("sources") or []:
        if s["kind"] == "covkg":
            t = f"[{s['id']}] **{s['title']}** ({', '.join(s['roles'])})"
            t += f" · published {s['dump_date']}" if s.get("dump_date") else ""
            t += f" · data used: {s['period_used_text']}" if s.get("period_used_text") else ""
        elif s["kind"] == "wikidata":
            t = f"[{s['id']}] **Wikidata** (population)" + (f" · retrieved {s['retrieved']}" if s.get("retrieved") else "")
        else:
            t = f"[{s['id']}] **{s['title']}** (no data query was needed)" + (f" · built {_day(s['generated'])}" if s.get("generated") else "")
        out.append(t)
    return out


def _num(v) -> str:
    return f"{v:,.0f}" if float(v) == int(v) else f"{v:,.2f}".rstrip("0").rstrip(".")


def calculation_line(c: dict, words: bool = True) -> str:
    """'Germany: 3 answered "Strongly disagree" ÷ 23 gave any answer × 100 = 13%'."""
    n, d = _num(c["numerator"]), _num(c["denominator"])
    if words:
        return f"{c['label']}: {n} ({c['numerator_is']}) ÷ {d} ({c['denominator_is']}) × 100 = {_num(c['result'])}%"
    return f"{c['label']}: {n} ÷ {d} × 100 = {_num(c['result'])}%"


def formula_line(p: dict) -> str:
    """One line for the compact block: the first calculation, or how the counts were made."""
    if p.get("calculations"):
        c, more = p["calculations"][0], len(p["calculations"]) - 1
        return calculation_line(c) + (f" ({more} more below)" if more else "")
    return " ".join(m["text"] for m in p.get("method") or [])
