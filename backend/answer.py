"""
THE ORCHESTRATOR: one question in, one answer out.

    question -> nlu.understand (rules + optional LLM, follow-ups via memory) -> CubePlan(s)
             -> query_builder.execute (templates -> SPARQL -> store, cached) -> DataFrame
             -> facts (every number computed here, in Python) -> narration (LLM prose that passes the
                number-grounding check, else a template built from the same facts) -> memory

Charts and the UI are added in phase 6; this module already returns everything they need
(op, data, facts, text, plans, SPARQL, caveats, timing, source).
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

import pandas as pd

from backend import charts
from backend import query_builder as qb
from backend.catalog import Catalog, get_catalog
from backend.entities import EntityLinker
from backend.explain import explain
from backend.memory import ConversationStore, Turn
from backend.narrator import narrate
from backend.nlu import understand
from store import with_prefixes

HELP = ("I answer questions about COVID-19 cases and deaths in the CovKG knowledge graph (2020 to 2022). Try:\n"
        "- \"Top 10 German states by cases in 2021\"\n"
        "- \"Compare Italy, Germany and India in 2021\"\n"
        "- \"Monthly cases in India in 2021\"\n"
        "- \"Share of cases by country in 2020\"\n"
        "- \"Deaths in the United States by race\" or \"PM2.5 bands in South Africa\"\n"
        "Follow-ups work too: \"and in 2022?\", \"their trend\", \"what about Austria?\", \"what does this chart show?\".")


@dataclass
class Answer:
    question: str
    session_id: str | None
    op: str
    text: str
    narration_source: str = "template"
    facts: dict = field(default_factory=dict)
    data: list = field(default_factory=list)        # one list of records per plan
    plans: list = field(default_factory=list)
    sparql: list = field(default_factory=list)
    caveats: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    clarification: str | None = None
    followup: str | None = None
    nlu_source: str = "rules"
    seconds: float = 0.0
    query_seconds: float = 0.0
    cached: bool = False
    source: str = ""
    chart_title: str = ""
    chart: str | None = None                        # Plotly figure as JSON
    chart_kind: str = "none"                        # bar | donut | lines | map | none
    table: list = field(default_factory=list)       # the rows behind the chart
    provenance: dict = field(default_factory=dict)  # where every number comes from (backend/provenance.py)
    asked_at: str = ""
    answered_at: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        # plain JSON types only (pandas Timestamps / numpy numbers would not serialise)
        import json
        return json.loads(json.dumps(d, default=str))


def load_population() -> dict:
    """{member IRI: {"population", "year", "qid"}} from data/population.json (backend.enrich_population)."""
    import json
    from backend.config import DATA_DIR
    p = DATA_DIR / "population.json"
    return json.loads(p.read_text(encoding="utf-8"))["members"] if p.exists() else {}


def _now() -> str:
    from datetime import datetime
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _fmt(v: float) -> str:
    return f"{v:,.0f}"


def _window(p: qb.CubePlan) -> str:
    """'2021', 'March 2021', '1 Jun 2020 to 31 Dec 2020', '2020 to 2022' (whole years)."""
    from datetime import date
    a, b = date.fromisoformat(p.time.start), date.fromisoformat(p.time.end)
    if a == b:
        return f"{a.day} {a.strftime('%b %Y')}"
    if (a.month, a.day, b.month, b.day) == (1, 1, 12, 31):
        return str(a.year) if a.year == b.year else f"{a.year} to {b.year}"
    import calendar
    whole_months = a.day == 1 and b.day == calendar.monthrange(b.year, b.month)[1]
    if whole_months and (a.year, a.month) == (b.year, b.month):
        return a.strftime("%B %Y")
    if whole_months:
        return f"{a.strftime('%B %Y')} to {b.strftime('%B %Y')}"
    return f"{a.day} {a.strftime('%b %Y')} to {b.day} {b.strftime('%b %Y')}"


def _measure_word(p: qb.CubePlan) -> str:
    return "deaths" if p.measure == "Deaths" else "cases"


SMALL_SAMPLE = 100          # survey shares below this many respondents carry a warning

LEVEL_WORD = {"country": "countries", "adm1": "states / regions", "adm2": "counties / districts",
              "continent": "continents"}


CUBOID_WORD = {"spatiotemporal": "case", "weather": "weather", "urbanicity": "urbanicity", "airpollution": "air-pollution",
               "vaccinehesitancy": "vaccine-hesitancy", "comorbidity": "comorbidity", "ethnicity": "ethnicity",
               "placeofdeath": "place-of-death", "occupation": "occupation", "climate": "climate"}


LEVEL_LABEL = {"country": "country", "adm1": "state / region", "adm2": "county / district", "continent": "continent",
               "diseaseSubtype": "disease", "diseaseType": "disease group", "race": "race", "raceType": "ethnic group",
               "deathPlaceType": "place-of-death type", "deathPlaceSubtype": "place of death",
               "urbanicityType": "urbanicity class", "urbanicitySubtype": "urbanicity subclass",
               "pollution": "air-quality band", "pollutant": "pollutant", "thermalSubtype": "temperature band",
               "thermalType": "temperature class", "humidity": "humidity band", "windspeed": "wind band",
               "precipitation": "precipitation band", "hesitancyScore": "survey answer",
               "vaccineAvailabilityTimeRange": "vaccine availability", "majorOccupation": "major occupation group",
               "submajorOccupation": "sub-major occupation group", "minorOccupation": "minor occupation group",
               "individualOccupation": "occupation"}


def level_label(level: str) -> str:
    return LEVEL_LABEL.get(level) or re.sub(r"(?<!^)([A-Z])", r" \1", level).lower()


def _names(vals: list, cat: Catalog | None) -> str:
    names = [qb.display_name((cat._by_iri().get(v, {}).get("name", v)) if cat and str(v).startswith("http") else v)
             for v in vals]
    return ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")


def _selection(p: qb.CubePlan, cat: Catalog | None) -> str:
    """' for Health Professionals, Health Associate Professionals in Turkey': members, then places."""
    members = [_names(v, cat) for lvl, v in p.filters.items() if lvl not in qb.GEO]
    places = [_names(v, cat) for lvl, v in p.filters.items() if lvl in qb.GEO]
    return (f" for {'; '.join(members)}" if members else "") + (f" in {'; '.join(places)}" if places else "")


def _when(p: qb.CubePlan) -> str:
    """'On 1 Jan 2021' for one day, 'In 2021' / 'In March 2021' otherwise."""
    return ("On " if p.time.start == p.time.end else "In ") + _window(p)


def _unit(mw: str, v: float) -> str:
    return mw[:-1] if v == 1 else mw


def coverage_notes(cat: Catalog, p: qb.CubePlan, countries: list[str]) -> list[str]:
    """Where the asked window goes beyond the data: "United States: case data runs 2020-01-22 to 2021-06-10"."""
    C = cat.cuboid(p.cuboid)
    cov = C.get("coverage", {}).get(p.measure)
    out = []
    for c in countries:
        e = (cov or {}).get(c)
        if cov is not None and not e:               # not a single value of this measure for this country
            out.append(f"{c}: CovKG's {CUBOID_WORD.get(p.cuboid, p.cuboid)} data holds no "
                       f"{'deaths' if p.measure == 'Deaths' else 'values of this measure'} for {c}")
            continue
        if not e or not e.get("first"):
            continue
        first, last = str(e["first"]), str(e["last"])
        first = cat.usable_from(p.cuboid, p.measure, c) or first      # garbled start set aside (US: from 9 Apr 2020)
        if len(first) == 7:                                   # months: compare with month starts / ends
            starts_late, ends_early = first > p.time.start[:7], last < p.time.end[:7]
        else:
            starts_late, ends_early = first > p.time.start, last < p.time.end
        if starts_late or ends_early:
            out.append(f"{c}: CovKG's {CUBOID_WORD.get(p.cuboid, p.cuboid)} data for "
                       f"{'deaths' if p.measure == 'Deaths' else 'this measure'} runs from {first} to {last}")
    return out


def _nothing(mw: str, sel: str, when: str, p: qb.CubePlan, cat: Catalog | None, countries: list,
             facts: dict, any_level: str | None = None) -> str:
    """The text for an empty result, and facts["status"]: 'data_quarantined' when the window falls in a stretch the
    data-quality audit set aside (a garbled start: not a zero), else 'no_records'. Never "no cases were recorded"
    for data that exists but is unusable."""
    blocked = []
    for c in countries or []:
        uf = cat.usable_from(p.cuboid, p.measure, c) if cat else None
        if uf and p.time.start and p.time.start < uf:
            blocked.append((c, uf))
    if blocked:
        facts["status"] = "data_quarantined"
        facts["usable_from"] = {c: uf for c, uf in blocked}
        whole = all(p.time.end and p.time.end < uf for _, uf in blocked)
        lead = "; ".join(f"its {mw} data for {c} is usable only from {uf}" for c, uf in blocked)
        return (f"CovKG cannot give {mw}{sel} {when[0].lower() + when[1:]}: {lead}. The running totals before that "
                f"date are garbled and were set aside by the data-quality check, so this is missing data, not zero "
                f"{mw}." + ("" if whole else " The rest of the window holds no values either."))
    facts["status"] = "no_records"
    if any_level:
        return f"No {mw} were recorded for any {any_level}{sel} {when[0].lower() + when[1:]}."
    return f"No {mw} were recorded{sel} {when[0].lower() + when[1:]}."


def _facts_and_text(op: str, plans: list[qb.CubePlan], frames: list[pd.DataFrame], places: list,
                    highlight: list | None = None, cat: Catalog | None = None,
                    population: dict | None = None, countries: list | None = None,
                    mentions: dict | None = None) -> tuple[dict, str, str]:
    """(facts, template text, chart title). Every number in the text comes from the facts."""
    p0 = plans[0]
    mw = _measure_word(p0)
    window = _window(p0)
    when = _when(p0)
    sel = _selection(p0, cat) if len(plans) == 1 else ""
    contributors = sorted(countries or [])
    if op == "total":
        df = pd.concat(frames, ignore_index=True)
        total = float(df["value"].sum()) if len(df) else 0.0
        by = [{"name": r["group"], "value": float(r["value"])} for _, r in df.sort_values("value", ascending=False).iterrows()]
        facts = {"measure": mw, "window": window, "total": total, "selection": sel.strip(), "by_place": by[:15],
                 "countries_with_data": contributors}
        title = f"New {mw}{sel}, {window}"
        if not by or total == 0:
            return facts, _nothing(mw, sel, when, p0, cat, contributors, facts), title
        named = " in " in sel
        if len(by) > 1:
            where = " (" + "; ".join(b["name"] + " " + _fmt(b["value"]) for b in by[:5]) + ")"
        else:
            where = "" if named else f" in {by[0]['name']}"
        if named and contributors and not any(c in sel for c in contributors):
            where += f" (data for {', '.join(contributors)})"        # "in Asia" -> which countries counted
        return facts, f"{when}, {_fmt(total)} {_unit(mw, total)} were recorded{sel}{where}.", title
    if op in ("trend", "profile"):
        df = pd.concat(frames, ignore_index=True)
        series = []
        for name, g in df.groupby("series", sort=False):
            g = g.sort_values("period")
            pk = g.loc[g["value"].idxmax()]
            series.append({"name": name, "total": float(g["value"].sum()), "peak_period": pk["period"],
                           "peak_value": float(pk["value"]), "periods": int(len(g)),
                           "first_period": g["period"].iloc[0], "last_period": g["period"].iloc[-1]})
        series.sort(key=lambda s: -s["total"])
        who = ", ".join(p["name"] for p in places) or "all countries with data"
        grain = p0.time.grain
        facts = {"measure": mw, "window": window, "grain": grain, "places": who, "series": series}
        title = f"New {mw} per {grain}: {who}, {window}"
        if not series:
            text = _nothing(mw, sel, when, p0, cat, contributors, facts)
            return facts, (text if facts["status"] == "data_quarantined" else f"There is no {mw} data for {who} in {window}."), title
        lines = [f"{s['name']}: {_fmt(s['total'])} new {mw} in total; the highest {grain} was {s['peak_period']} "
                 f"with {_fmt(s['peak_value'])}." for s in series[:5]]
        head = (f"Over {window}, " if len(series) > 1 else f"Over {window}, {who} recorded ")
        if len(series) == 1:
            s = series[0]
            text = (f"{head}{_fmt(s['total'])} new {mw}. The highest {grain} was {s['peak_period']} with "
                    f"{_fmt(s['peak_value'])} new {mw}; the data runs from {s['first_period']} to {s['last_period']}.")
        else:
            text = head + " ".join(lines)
        return facts, text, title

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values("value", ascending=p0.order == "asc").reset_index(drop=True)
    level = p0.group_by
    items = [{"name": r["group"], "value": float(r["value"]),
              **({"share_percent": float(r["share"])} if "share" in r and pd.notna(r.get("share")) else {}),
              **({"population": population[r["iri"]]["population"], "population_year": population[r["iri"]].get("year")}
                 if population and r.get("iri") in population else {})}
             for _, r in df.head(15).iterrows()]
    facts = {"measure": mw, "window": window, "level": level, "groups_shown": len(df), "items": items}
    if items and all(i["value"] == 0 for i in items):
        # a ranking of zeros is no answer: "Alzheimer disease had the most deaths (0)" would be wrong
        title = f"New {mw} by {level_label(level)}, {window}"
        return facts, _nothing(mw, sel, when, p0, cat, contributors, facts, level_label(level)), title
    if mentions and level == mentions["level"]:
        return _mention_text(items, facts, mentions, when, sel, lab_level=level_label(level), window=window, mw=mw)
    if op in ("share", "breakdown"):
        # only where it is the whole the shares refer to; in a ranking the LLM read the sum of the bars
        # shown as "the country's total" ("24,920,072 cases reported across the country")
        facts["sum_of_values_shown"] = float(df["value"].sum())
    facts["filters"] = sel.strip()
    lab = level_label(level)
    title = {"rank": f"{'Lowest' if p0.order == 'asc' else 'Top'} {LEVEL_WORD.get(level, lab)} by new {mw}",
             "compare": f"New {mw}: comparison", "share": f"Share of new {mw}",
             "breakdown": f"New {mw} by {lab}"}.get(op, f"New {mw}") + f", {window}" + (f" ({sel.strip()})" if sel else "")
    if not items:
        return facts, _nothing(mw, sel, when, p0, cat, contributors, facts), title
    top = items[0]
    hl = [i for i in items if i["name"] in {qb.display_name(h) for h in (highlight or [])}]
    if hl:
        facts["asked_about"] = [i["name"] for i in hl]
    if hl and "share_percent" in hl[0]:              # "what share ... in nursing homes?" answers THAT first
        h = hl[0]
        text = (f"{when}, {h['name']} accounts for {_fmt(h['value'])} of the {_fmt(facts['sum_of_values_shown'])} "
                f"{mw} shown{sel} ({h['share_percent']:.1f}%)." + ("" if h is top else
                f" The largest {lab} is {top['name']} with {top['share_percent']:.1f}%."))
    elif op in ("share", "breakdown") and len(items) == 1:
        text = (f"{when}, the only {lab} recorded{sel} was {top['name']}, with {_fmt(top['value'])} new "
                f"{_unit(mw, top['value'])}.")
    elif op in ("share", "breakdown") and "share_percent" in top:
        rest = "; ".join(f"{i['name']} {i['share_percent']:.1f}%" for i in items[1:4])
        text = (f"{when}, {top['name']} has the largest share{sel} with {_fmt(top['value'])} new {mw} "
                f"({top['share_percent']:.1f}% of the {_fmt(facts['sum_of_values_shown'])} shown)." + (f" Next: {rest}." if rest else ""))
    elif op == "compare" or len(plans) > 1:
        parts = "; ".join(f"{i['name']} {_fmt(i['value'])}" for i in items)
        text = f"New {mw} {when[0].lower() + when[1:]}{sel}: {parts}. {top['name']} has the most."
    else:
        word = "fewest" if p0.order == "asc" else "most"
        nxt = "; ".join(f"{i['name']} ({_fmt(i['value'])})" for i in items[1:4])
        if len(items) == 1 or p0.top_n == 1:
            text = f"{when}, {top['name']} had the {word} new {mw}{sel}, with {_fmt(top['value'])}."
        else:
            text = (f"{when}, {top['name']} had the {word} new {mw} among the {facts['groups_shown']} "
                    f"{LEVEL_WORD.get(level, lab)} shown{sel}, with {_fmt(top['value'])}." + (f" Next: {nxt}." if nxt else ""))
    if "population" in top:
        text += (f" {top['name']}'s population is {_fmt(top['population'])}"
                 + (f" ({top['population_year']})" if top.get("population_year") else "")
                 + " according to Wikidata (CovKG itself holds no population figures).")
    return facts, text, title


def _mention_text(items: list, facts: dict, m: dict, when: str, sel: str, lab_level: str, window: str,
                  mw: str) -> tuple[dict, str, str]:
    """Overlapping categories (comorbidity): counts of death records MENTIONING each condition, as a share of all
    COVID deaths in the reference data set. The shares do not add up to 100% and are never summed."""
    src = {"placeofdeath": "CovKG's place-of-death data (CDC)"}.get(m["reference"], m["reference"])
    facts.pop("sum_of_values_shown", None)
    facts["mentions"] = {"covid_deaths": m["deaths"], "denominator_source": src}
    title = f"COVID {mw} mentioning each {lab_level}, {window}" + (f" ({sel.strip()})" if sel else "")
    if not items:
        facts["status"] = "no_records"                 # monthly counts: no running-total quarantine applies
        return facts, f"No {mw} were recorded{sel} {when[0].lower() + when[1:]}.", title
    top = items[0]
    if m["deaths"] > 0 and "share_percent" in top:
        rest = "; ".join(f"{i['name']} {i['share_percent']:.1f}%" for i in items[1:4])
        text = (f"{when}, {top['name']} was the {lab_level} most often mentioned{sel}: on {_fmt(top['value'])} COVID "
                f"death records, {top['share_percent']:.1f}% of the {_fmt(m['deaths'])} COVID {mw} in {src} for the same "
                f"states and period." + (f" Next: {rest}." if rest else "")
                + f" A death can mention several {lab_level}s, so these percentages add up to more than 100% and the "
                f"counts must not be added together.")
    else:
        text = (f"{when}, {top['name']} was the {lab_level} most often mentioned{sel}, on {_fmt(top['value'])} COVID "
                f"death records. No share is given: {src} has no death count for the same states and period. A death "
                f"can mention several {lab_level}s, so the counts must not be added together.")
    if m.get("over_100"):
        text += (f" Note: for {', '.join(m['over_100'])} the mentions exceed the death count of the reference data, "
                 "so the two CDC data sets disagree for this selection.")
    return facts, text, title


def _ratio_facts(plans: list[qb.CubePlan], frames: list[pd.DataFrame], ratio: dict) -> tuple[dict, str, str, pd.DataFrame]:
    """Numerator / denominator per place (or per time step) -> share of respondents in percent."""
    if plans[0].op == "trend":
        return _ratio_trend(plans, frames, ratio)
    num = frames[0].groupby("group")["value"].sum()
    den = frames[1].groupby("group")["value"].sum()
    df = pd.DataFrame({"num": num, "den": den}).fillna(0)
    df = df[df["den"] > 0]
    df["share"] = (df["num"] / df["den"] * 100).round(1)
    df = df.sort_values(["share", "den"], ascending=[False, False])
    window = _window(plans[0])
    answers = " or ".join(f'"{a}"' for a in ratio["answers"])
    rng = f" for vaccines {ratio['range'].lower()}" if ratio.get("range") else ""
    items = [{"name": n, "share_percent": float(r["share"]), "answered_hesitant": float(r["num"]),
              "respondents": float(r["den"])} for n, r in df.iterrows()]
    facts = {"window": window, "answers": ratio["answers"], "range": ratio.get("range"), "items": items}
    title = f"Share of survey respondents answering {answers}{rng}"
    if not items:
        return facts, f"No country has survey answers{rng} in {window} (only \"did not respond\").", title, df
    t = items[0]
    rest = "; ".join(f"{i['name']} {i['share_percent']:.1f}%" for i in items[1:4])
    text = (f"{t['name']}: {t['share_percent']:.1f}% of its {_fmt(t['respondents'])} survey respondents answered "
            f"{answers}{rng}" + (" (the highest share)" if len(items) > 1 else "") + "."
            + (f" Next: {rest}." if rest else ""))
    out = df.reset_index().rename(columns={"index": "group", "share": "value"})
    out = out.rename(columns={out.columns[0]: "group"}) if "group" not in out else out
    return facts, text, title, out


def _ratio_trend(plans, frames, ratio) -> tuple[dict, str, str, pd.DataFrame]:
    """Share of respondents per time step (and per place when several are compared)."""
    keys = [k for k in ("series", "period") if k in frames[0].columns and k in frames[1].columns]
    num = frames[0].groupby(keys)["value"].sum()
    den = frames[1].groupby(keys)["value"].sum()
    df = pd.DataFrame({"num": num, "den": den}).fillna(0)
    df = df[df["den"] > 0]
    df["value"] = (df["num"] / df["den"] * 100).round(1)
    df = df.reset_index()
    answers = " or ".join(f'"{a}"' for a in ratio["answers"])
    rng = f" for vaccines {ratio['range'].lower()}" if ratio.get("range") else ""
    title = f"Share of survey respondents answering {answers}{rng}, over time"
    window = _window(plans[0])
    points = [{"period": str(r["period"]), "share_percent": float(r["value"]), "respondents": float(r["den"]),
               **({"series": str(r["series"])} if "series" in df.columns else {})} for _, r in df.iterrows()]
    facts = {"window": window, "answers": ratio["answers"], "range": ratio.get("range"), "series": points}
    if not points:
        return facts, f"No survey answers{rng} in {window} (only \"did not respond\").", title, df
    hi = max(points, key=lambda x: x["share_percent"])
    text = (f"The share of survey respondents answering {answers}{rng} went from {points[0]['share_percent']:.1f}% "
            f"({points[0]['period']}) to {points[-1]['share_percent']:.1f}% ({points[-1]['period']}); the highest was "
            f"{hi['share_percent']:.1f}% ({hi['period']}).")
    return facts, text, title, df


class Assistant:
    def __init__(self, store, catalog: Catalog | None = None, memory: ConversationStore | None = None):
        self.store = store
        self.cat = catalog or get_catalog()
        self.linker = EntityLinker(self.cat)
        self.memory = memory or ConversationStore()

    def ask(self, question: str, session_id: str | None = None) -> Answer:
        t0 = time.perf_counter()
        asked_at = _now()
        last = self.memory.last(session_id) if session_id else None
        u = understand(question, self.linker, self.cat, last)
        a = Answer(question, session_id, u.op, "", notes=list(u.notes), followup=u.followup, nlu_source=u.nlu_source,
                   asked_at=asked_at)
        u.slots["aux"] = []                       # results behind a denominator or a remainder (for the provenance)
        results: list = []

        if u.op == "explain":
            a.text, a.facts = explain(question, last)
            a.seconds = round(time.perf_counter() - t0, 3)
            a.answered_at = _now()
            return a                              # explaining does not replace the remembered chart
        if u.op == "help":
            a.text = HELP
        elif u.clarification:
            a.clarification = a.text = u.clarification
            a.facts = dict(u.slots.get("refusal_facts") or {})
        elif u.op == "catalog":
            a.text, a.facts = self._catalog(u)
        elif u.op in ("align", "correlate"):
            # understood (phase D); the join planner that puts two data sets side by side is phase E
            sets = " and ".join(CUBOID_WORD.get(c, c) for c in u.slots.get("datasets") or [])
            a.clarification = a.text = (f"I understood this as {'a correlation of' if u.op == 'correlate' else 'putting'} "
                                        f"CovKG's {sets} data {'' if u.op == 'correlate' else 'side by side '}for the same "
                                        f"regions and period. Combining two data sets in one answer is not supported "
                                        f"yet, so I cannot answer it; each data set can be asked about on its own.")
            a.facts = {"status": "not_supported_yet"}
        else:
            missing: list[str] = []
            from backend import overlap
            u.plans, op2 = overlap.guard(u.plans, u.op, self.cat, a.notes)
            if op2 != u.op:
                u.op = a.op = op2
            try:
                try:
                    results = self._run(u.plans, missing)
                except qb.AcrossError as e:
                    # the other cuboid's condition cannot be matched for any country asked (US occupation
                    # deaths are yearly; weather is daily): refuse; never answer without the condition
                    for x in u.slots.get("across") or []:
                        u.slots.setdefault("unmet", []).append({"text": x["text"], "cuboid": x["cuboid"], "reason": str(e)})
                    u.slots["across"] = []
                    results = []
                    a.clarification = a.text = "I cannot answer that as asked."
            except qb.PlanError as e:
                a.clarification = a.text = f"I cannot answer that from CovKG: {e}"
                results = []
            if results:
                u.slots["mentions"] = overlap.shares(results, self.cat, self.store)
                u.slots["aux"] += (u.slots["mentions"] or {}).pop("aux", [])
                self._compose(a, u, question, results)
                for m in missing:                          # "cases and deaths" where only cases exist
                    a.text += f"\n\n**{m[0].upper() + m[1:]}.**"
                    a.caveats.append(m)
                self._unclassified(a, u, results)
                self._across_zero(a, u, results)
            if a.clarification and u.slots.get("cuboid") and "no country" in a.clarification:
                a.text = a.clarification = a.clarification + self._coverage_hint(u.slots["cuboid"])
            if a.clarification and u.slots.get("across"):
                # the question was refused for another reason: still say where the condition could be matched
                a.text = a.clarification = a.clarification + "\n\n**Also note:** " + "; ".join(
                    f"\"{x['text']}\" comes from CovKG's {CUBOID_WORD.get(x['cuboid'], x['cuboid'])} data, matched by the same "
                    f"region and day; it covers {', '.join(self._daily_countries(x['cuboid']))}" for x in u.slots["across"]) + "."
            elif u.slots.get("across") and results:
                note = "; ".join(
                    f"\"{x['text']}\" was matched with CovKG's {CUBOID_WORD.get(x['cuboid'], x['cuboid'])} data: "
                    + (f"each record takes its region's {level_label(x['level'])} on that same day" if x.get("group") else
                       f"only records whose region had {' or '.join(qb.display_name(v) for v in x['values'])} "
                       f"{level_label(x['level'])} on that same day are counted") for x in u.slots["across"])
                a.caveats.insert(0, note)
                a.text = f"**Combined with {CUBOID_WORD.get(u.slots['across'][0]['cuboid'], '')} data:** {note}.\n\n" + a.text
            if u.slots.get("unmet"):
                # a condition that could not be applied LEADS the answer: never a silent omission
                lead = "; ".join(f"\"{x['text']}\" is recorded in CovKG's {CUBOID_WORD.get(x['cuboid'], x['cuboid'])} data, "
                                 + (f"but {x['reason']}" if x.get("reason") else
                                    f"which cannot be combined with the {CUBOID_WORD.get(u.slots['cuboid'], u.slots['cuboid'])} data")
                                 for x in u.slots["unmet"])
                if a.clarification and a.clarification != "I cannot answer that as asked.":
                    a.text = a.clarification = a.clarification + f"\n\n**Also not applicable:** {lead}."
                else:
                    # a condition that cannot be applied stops the question (docs/DESIGN_V2.md §3.2)
                    a.text = a.clarification = (f"I cannot answer that as asked: {lead}. I will not answer without "
                                                f"that condition, because the result would not be what you asked.")
                    a.table, a.chart, a.chart_kind, a.facts = [], None, "none", {"status": "condition_not_applicable"}
                    results = []
        from backend import provenance
        provenance.attach(a, u, results, self.cat, self.store, question)
        slim = {k: v for k, v in u.slots.items() if k != "aux"}      # the conversation does not need the result tables
        a.seconds = round(time.perf_counter() - t0, 3)
        a.answered_at = _now()
        if session_id and u.slots.get("ambiguous"):
            # remember the pending question, so "Logan County, Ohio" completes it
            self.memory.add(session_id, Turn(question=question, slots=slim, answer={"op": "clarify"}))
        elif session_id and not a.clarification:
            self.memory.add(session_id, Turn(question=question, slots=slim,
                                             result_members=self._shown(u, a),
                                             answer={"op": u.op, "measure": u.slots.get("measure"),
                                                     "chart_title": a.chart_title, "facts": a.facts, "text": a.text}))
        return a

    def _catalog(self, u) -> tuple[str, dict]:
        """Coverage questions, answered from catalog.json with no query (docs/DESIGN_V2.md §3.4)."""
        from backend import coverage
        from backend.parser import _country_of
        countries = {c for c in (_country_of(p) for p in u.slots.get("places") or []) if c}
        sets = set(u.slots.get("datasets") or []) - ({"spatiotemporal"} if countries and len(
            u.slots.get("datasets") or []) == 1 and u.slots.get("datasets") == ["spatiotemporal"] else set())
        rows = [r for r in coverage.rows(self.cat)
                if (not countries or r["country"] in countries) and (not sets or r["key"] in sets)]
        if not rows:
            where = ", ".join(sorted(countries)) or "that request"
            return f"CovKG holds no data for {where}.", {"status": "no_records"}
        lines = []
        for r in rows:
            held = "; ".join(f"{w} {v}" for w, v in (("cases", r["cases"]), ("deaths", r["deaths"])) if v)
            lines.append(f"- **{r['data set']}**, {r['country']}: {held}; by {r['geography']}; split by {r['split by']}")
        head = "What CovKG holds" + (f" for {', '.join(sorted(countries))}" if countries else "") + ":"
        return head + "\n" + "\n".join(lines), {"status": "ok", "rows": len(rows)}

    def _unclassified(self, a: Answer, u, results: list) -> None:
        """A split by a dimension must say how much has NO class in that dimension. 436 US counties have no
        urbanicity class in CovKG and hold 17.96 M of 32.35 M cases: "urban 9.7 M vs rural 4.7 M" alone
        would badly mislead. The same plan without that dimension gives the whole; the rest is unclassified."""
        import dataclasses
        if u.op not in ("breakdown", "compare", "share") or u.slots.get("ratio"):
            return
        for r in results:
            p = r.plan
            if p.group_by in qb.GEO or not p.group_by or r.df.empty:
                continue
            from backend import overlap
            if overlap.overlapping(self.cat, p.cuboid, p.group_by):
                continue                                 # mentions: no whole to compare with
            C = self.cat.cuboid(p.cuboid)
            if qb._layout(C) == "replicated":           # copies per band: parts never add up to a whole
                continue
            dim = self.cat.level(p.group_by).get("dimension")
            same_dim = {lv for lv in p.filters if lv not in qb.GEO and (self.cat.level(lv).get("dimension") == dim
                                                                          or lv == p.group_by)}
            members = len(self.cat.members_of(p.group_by)) or None
            if p.group_by in p.filters and members and len(p.filters[p.group_by]) < members:
                continue                                 # a chosen subset of classes is not meant to add up
            whole_plan = dataclasses.replace(p, op="rank", group_by="country", top_n=None,
                                             filters={k: v for k, v in p.filters.items() if k not in same_dim},
                                             across=[x for x in p.across if not x.get("group")])
            try:
                whole = qb.execute(whole_plan, self.store, self.cat)
            except qb.PlanError:
                continue
            total, parts = float(whole.df["value"].sum()), float(r.df["value"].sum())
            rest = total - parts
            if total > 0 and rest > 0.005 * total:
                mw = "deaths" if p.measure == "Deaths" else "cases"
                note = (f"{_fmt(rest)} of the {_fmt(total)} {mw} ({100 * rest / total:.1f}%) are recorded with no "
                        f"{level_label(p.group_by)} in CovKG, so they are in none of the groups shown")
                a.caveats.append(note)
                key = "deaths" if p.measure == "Deaths" else "cases"
                f = a.facts.get(key, a.facts) if isinstance(a.facts.get(key), dict) else a.facts
                u.slots["aux"].append({"role": "whole", "plan": whole.plan, "countries": sorted(whole.semantics),
                                       "purpose": f"all {mw}, with or without a {level_label(p.group_by)}",
                                       "sparql": [x.sparql for x in whole.parts], "data": whole.df.to_dict("records")})
                f["not_classified"], f["total_including_unclassified"] = rest, total
                if note not in a.text:
                    a.text += f"\n\n**Note:** {note[0].upper() + note[1:]}."
            a.query_seconds = round(a.query_seconds + whole.seconds, 3)

    def _run(self, plans: list, missing: list) -> list:
        """Execute the plans. When a question asks for SEVERAL measures, a measure the data lacks (Bangladesh's
        weather rows hold no deaths) is reported in `missing` instead of sinking the measures that exist."""
        results = []
        several = len({p.measure for p in plans}) > 1
        for p in plans:
            try:
                results.append(qb.execute(p, self.store, self.cat))
            except qb.AcrossError:
                raise
            except qb.PlanError as e:
                if not several:
                    raise
                missing.append(str(e))
        if not results and missing:
            raise qb.PlanError("; ".join(missing))
        return results

    def _across_zero(self, a: Answer, u, results: list) -> None:
        """A combined question that sums to 0 has two very different causes: no record fell on such a day
        (a true zero), or the other data set holds nothing for those regions and days (nothing was checked).
        The same plans with EVERY class of the condition tell them apart."""
        import dataclasses
        if not u.slots.get("across") or any(float(r.df["value"].sum()) for r in results if not r.df.empty):
            return
        anyclass = []
        for r in results:
            acr = [dict(x, values=sorted({m["name"] for m in self.cat.members_of(x["level"])})) for x in r.plan.across]
            try:
                anyclass.append(qb.execute(dataclasses.replace(r.plan, across=acr), self.store, self.cat))
            except qb.PlanError:
                return
        matched = sum(float(x.df["value"].sum()) for x in anyclass if not x.df.empty)
        words = " and ".join(f"\"{x['text']}\"" for x in u.slots["across"])
        wb = CUBOID_WORD.get(u.slots["across"][0]["cuboid"], "")
        mw = "deaths" if u.slots.get("measure") == "Deaths" else "cases"
        if matched:
            note = (f"{_fmt(matched)} {mw} of this selection fall on days the {wb} data records for the same region, "
                    f"but none on days matching {words}")
        else:
            note = (f"the {wb} data has no record for the regions and days of this selection, so {words} could not be "
                    f"checked: this is not a zero count")
            a.text = f"**Could not combine:** {note[0].upper() + note[1:]}."
        a.caveats.append(note)
        if note not in a.text:
            a.text += f"\n\n**Note:** {note[0].upper() + note[1:]}."
        a.facts["matched_any_class"] = matched

    def _daily_countries(self, cuboid: str) -> list[str]:
        """Countries with day-by-day values in a cuboid (any measure)."""
        cov = self.cat.cuboid(cuboid).get("coverage", {})
        return sorted({c for m in cov.values() for c, e in m.items() if e.get("first")}) or             self.cat.countries_with_data(cuboid)

    def _coverage_hint(self, cuboid: str) -> str:
        """'. CovKG's occupation data covers Slovakia (cases), Turkey (cases), United States (deaths, per year).'"""
        C = self.cat.cuboid(cuboid)
        cov = C.get("coverage", {})
        parts = []
        for c in C.get("countries_with_data", []):
            held = []
            for m in C["measures"]:
                e = cov.get(m, {}).get(c)
                if e:
                    word = "cases" if m == "Confirmed" else "deaths"
                    held.append(word + (", per year" if not e.get("first") and e.get("year_only") else ""))
            parts.append(c + (f" ({'; '.join(held)})" if held else ""))
        return f". CovKG's {CUBOID_WORD.get(cuboid, cuboid)} data covers {', '.join(parts)}."

    def _compose(self, a: Answer, u, question: str, results: list) -> None:
        """Facts, text, chart and table from the plan results, one block per measure."""
        a.plans = [r.plan.to_dict() for r in results]
        a.sparql = [with_prefixes(q) for r in results for p in r.parts for q in (p.sparql, p.sparql_attr) if q]
        a.caveats = list(dict.fromkeys(c for r in results for c in r.caveats))
        a.query_seconds = round(sum(r.seconds for r in results), 3)
        a.cached = all(r.cached for r in results)
        a.source = results[0].source
        a.data = [r.df.to_dict("records") for r in results]
        population = load_population() if u.slots.get("want_population") else None
        if u.slots.get("want_population") and not population:
            a.notes.append("population is not in CovKG and the Wikidata population file is missing "
                           "(run python -m backend.enrich_population once)")
        by_measure: dict[str, list] = {}
        for r in results:
            by_measure.setdefault(r.plan.measure, []).append(r)
        texts, facts_all, chart_src = [], {}, None
        for measure, rs in by_measure.items():
            plans = [r.plan for r in rs]
            countries = sorted({c for r in rs for c in r.semantics})
            for note in coverage_notes(self.cat, plans[0], countries):
                if note not in a.caveats:
                    a.caveats.append(note)
            if u.slots.get("ratio"):
                facts, text, title, df = _ratio_facts(plans, [r.df for r in rs], u.slots["ratio"])
                frames_for_chart = [df]
                plans_for_chart = [plans[0]]
            else:
                facts, text, title = _facts_and_text(u.op, plans, [r.df for r in rs], u.slots.get("places", []),
                                                     u.slots.get("highlight"), self.cat, population, countries,
                                                     u.slots.get("mentions"))
                frames_for_chart, plans_for_chart = [r.df for r in rs], plans
            texts.append(text)
            facts_all["deaths" if measure == "Deaths" else "cases"] = facts
            if chart_src is None:
                chart_src = (plans_for_chart, frames_for_chart, title)
        for f in facts_all.values():
            f.setdefault("status", "ok")                 # ok | no_records | data_quarantined
        st = {f["status"] for f in facts_all.values()}
        a.facts = facts_all if len(facts_all) > 1 else next(iter(facts_all.values()))
        if len(facts_all) > 1:
            a.facts["status"] = "data_quarantined" if "data_quarantined" in st else ("ok" if "ok" in st else "no_records")
        if u.slots.get("scope_note"):                   # countries left out of a question that named none
            a.caveats.insert(0, u.slots["scope_note"])
            texts.append(f"**Scope:** {u.slots['scope_note']}")
        a.facts["caveats"] = a.caveats
        template = "\n\n".join(texts)
        plans_c, frames_c, a.chart_title = chart_src
        a.text, a.narration_source = narrate(question, a.chart_title, a.facts, template)
        if u.slots.get("ratio"):
            small = [i["name"] for f in facts_all.values() if isinstance(f, dict) for i in f.get("items") or []
                     if i.get("respondents", SMALL_SAMPLE) < SMALL_SAMPLE]
            if small:
                a.caveats.append(f"small sample: fewer than {SMALL_SAMPLE} survey respondents in {', '.join(small)}, so "
                                 "these percentages are rough and small differences between them mean little")
        op_for_chart = "rank" if u.op == "total" or u.slots.get("mentions") else u.op   # mentions: bars, never a donut
        if u.slots.get("ratio") and u.op not in ("trend",):
            op_for_chart = "rank"                        # shares of respondents per place: bars
        a.chart, a.table, a.chart_kind = charts.build(op_for_chart, [p.to_dict() for p in plans_c],
                                                      [f.to_dict("records") for f in frames_c], question,
                                                      a.chart_title, u.slots.get("highlight"),
                                                      mentions=bool(u.slots.get("mentions")))
        if len(by_measure) > 1:                       # the table holds every measure
            a.table = [dict(row, measure=("deaths" if m == "Deaths" else "cases"))
                       for m, rs in by_measure.items() for r in rs
                       for row in r.df.rename(columns={"group": "name"}).drop(columns=["iri"], errors="ignore").to_dict("records")]
        if population and a.table:
            for row in a.table:
                iri = next((r.get("iri") for rs in by_measure.values() for r0 in rs
                            for r in r0.df.to_dict("records") if r.get("group") == row.get("name")), None)
                if iri in population:
                    row["population (Wikidata)"] = population[iri]["population"]

    def _shown(self, u, a: Answer) -> list[dict]:
        """The members on screen, so "their trend" refers to exactly them."""
        out = []
        for plan, rows in zip(a.plans, a.data):
            level = plan.get("group_by") or plan.get("series_by")
            if not level or level not in qb.GEO:
                continue
            for r in rows:
                iri = r.get("iri") or r.get("ser")
                name = r.get("group") or r.get("series")
                if iri and name and all(m["iri"] != iri for m in out):
                    out.append({"level": level, "name": name, "iri": iri,
                                "path": self.cat.member_path(iri) or [name]})
        return out or list(u.slots.get("places", []))
