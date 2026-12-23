"""
THE LLM PARSER (docs/DESIGN_V2.md §3, phase D): question -> structured plan -> resolved, VALIDATED slots.

    js = parse(question, cat, linker, last)              # the LLM's plan (structured outputs) or None
    slots, explicit, notes, refusal = resolve(js, ...)   # names -> catalog members; coverage checks

The LLM fills in a form whose schema is generated from the catalog (data sets, measures, levels and
intents are enums). The reply is constrained by Anthropic's native structured outputs
(output_config.format), so it always parses. The schema has no optional and no union-typed fields
(empty strings, 0, "none" and "auto" stand for "not asked"), which keeps the compiled grammar small and
its 24-hour grammar cache warm; it changes only when the catalog's levels change.

The LLM chooses member names from the lists in the cached system prompt (retrieve-then-choose with the
whole list: every non-geographic dimension has at most 436 members). It never writes SPARQL, IRIs or
numbers. Places are resolved by the EntityLinker.

HARD RULE (no silent drops): every restriction the question makes must either be applied to the query
or stop it. An unknown name, a filter the data cannot apply (a dimension a country does not record,
a measure it does not hold, a condition from a data set that cannot be matched day by day), a time
outside the data, a time grain finer than the data, or adding up overlapping categories -> a refusal
that says why and what can be asked instead. A plan never falls through to an unfiltered query.
"""
from __future__ import annotations

import copy
import json
import re
from datetime import date

from backend.catalog import Catalog
from backend.entities import FIRST, LAST, GEO_LEVELS, EntityLinker, fold

INTENTS = ["total", "rank", "trend", "compare", "share", "breakdown", "profile",
           "align", "correlate", "catalog", "explain", "help"]
MEASURES = ["Confirmed", "Deaths", "both", "unspecified"]
GRAINS = ["auto", "day", "month", "year"]
TIME_LEVELS = ("day", "month", "year")
DATE_PATTERN = r"^(\d{4}-\d{2}-\d{2})?$"
PLACE_MIN_SCORE = 90          # EntityLinker similarity: typos pass ("Bavria"), different names do not
CUBOID_WORDS = {"spatiotemporal": "case and death", "comorbidity": "comorbidity", "ethnicity": "race and ethnicity",
                "occupation": "occupation", "placeofdeath": "place-of-death", "urbanicity": "urbanicity",
                "weather": "weather", "airpollution": "air-pollution", "vaccinehesitancy": "vaccine-hesitancy"}


# Codes accepted only when a place is given ALONE (the LLM lists places one by one): in running text
# "IN", "OR" or "ME" are words, so these are not aliases of the question scanner (backend/entities.py).
US_STATES = {"AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
             "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
             "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
             "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
             "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
             "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
             "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
             "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
             "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington",
             "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming"}
COUNTRY_CODES = {"AF": "Afghanistan", "AT": "Austria", "AU": "Australia", "BD": "Bangladesh", "CA": "Canada",
                 "HR": "Croatia", "DK": "Denmark", "FI": "Finland", "FR": "France", "DE": "Germany", "GR": "Greece",
                 "IN": "India", "ID": "Indonesia", "IE": "Ireland", "IL": "Israel", "IT": "Italy", "JP": "Japan",
                 "LT": "Lithuania", "NL": "Netherlands", "PL": "Poland", "SK": "Slovakia", "ZA": "South Africa",
                 "ES": "Spain", "SE": "Sweden", "TR": "Turkey", "US": "United States", "USA": "United States"}


# ============================================================================ schema and prompt
def _levels(cat: Catalog) -> list[str]:
    return sorted(lv for lv in cat.data["levels"] if lv not in TIME_LEVELS)


def plan_schema(cat: Catalog) -> dict:
    """Every field required, none nullable: 0 optional and 0 union parameters (limits 24 and 16)."""
    strings = {"type": "array", "items": {"type": "string"}}
    props = {
        "intent": {"type": "string", "enum": INTENTS},
        "followup_mode": {"type": "string", "enum": ["new", "refine"]},
        "datasets": {"type": "array", "items": {"type": "string", "enum": sorted(cat.cuboids_with_data())}},
        "measure": {"type": "string", "enum": MEASURES},
        "places": strings,
        "members": strings,
        "unmatched_terms": strings,
        "start": {"type": "string", "pattern": DATE_PATTERN},
        "end": {"type": "string", "pattern": DATE_PATTERN},
        "grain": {"type": "string", "enum": GRAINS},
        "group_by": {"type": "string", "enum": ["none"] + _levels(cat)},
        "top_n": {"type": "integer"},
        "order": {"type": "string", "enum": ["desc", "asc"]},
        "per_100k": {"type": "boolean"},
        "output_hint": {"type": "string", "enum": ["auto", "text", "chart"]},
        "why": {"type": "boolean"},
        "sum_overlapping": {"type": "boolean"},
        "include_population": {"type": "boolean"},
        "level_choice": {"type": "string", "enum": ["default", "as_named"]},
    }
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


PROMPT = """You turn questions about CovKG, a COVID-19 knowledge graph, into a query plan (JSON that follows the schema).
You never answer the question and never invent numbers. Fill every field; use "", 0, "none", "auto", false or [] for
anything the question does not ask.

DATA ({first} to {last}). Each data set ("datasets" enum) is a separate cube:
{cuboids}

Geography levels, coarse to fine: continent, country, adm1 (state, province, region), adm2 (county, district).

MEMBERS of the non-geographic levels (choose names EXACTLY as written here; a parent level groups its children):
{members}

FIELDS
- intent:
  total      one number (how many ...)            rank       top or bottom places or members (group_by = their level)
  trend      a measure over time                  compare    two or more places or members side by side
  share      the part one member or place has of a whole (what share / percentage of ...)
  breakdown  a measure split by a non-geographic dimension (group_by = that level)
  profile    an overview of one place             align      two data sets side by side for the same regions and time
  correlate  whether two quantities move together (correlated, related, linked, associated)
             (align = showing a measure of one data set next to a quantity from another, region by region, e.g.
             deaths by state beside each state's share of windy days; it is not a breakdown)
  catalog    what data CovKG has (coverage, periods, which countries or data sets)
  explain    explain the chart already on screen  help       what the assistant can do
- datasets: the subject's data set first, then any data set that supplies a condition ("on rainy days") or the
  second side of an align/correlate. Cases and deaths without any other dimension are "spatiotemporal".
- measure: cases or infections = Confirmed; deaths = Deaths; "both" if both are asked; otherwise "unspecified".
- places: every place named, as its full English name ("TX" -> "Texas", "NL" -> "Netherlands",
  "Logan County, Ohio"). No place named: [].
- members: the catalog members a restriction means, chosen from the lists above. Map everyday words by meaning,
  not spelling: synonyms, plurals, colloquial words and broader words all map ("lung cancer" -> "Malignant
  neoplasms"; "cops" -> "Protective Services Workers"; "teachers" -> "Teaching Professionals", the parent member
  that covers them; "on windy days" -> "Moderate Wind", "Strong Wind").
  Prefer the MOST SPECIFIC members that match the phrase exactly in meaning ("scorching" -> the hottest thermal
  subtype class, not a broad type). A GROUP OF PEOPLE described by field or kind ("lawyers", "factory workers",
  "people in teaching") is always one or more ISCO group members (major, sub-major or minor), never a list of
  individual job titles; an individual occupation only when the user names that one job.
  When the question asks WHICH member of a dimension is highest or how a dimension splits ("which humidity class",
  "by disease", "comorbidity mentions"), do NOT list its members: set group_by to that level instead.
- unmatched_terms: a restricting phrase only if NO member is close in meaning (CovKG has no age, sex, vaccination
  status, income or variant). Never drop a restriction silently: it goes in members or in unmatched_terms.
- start, end: YYYY-MM-DD, or "" when no time is named. A year = 1 Jan to 31 Dec. Conventions: early = first four
  months, mid = May to August, late = September to December, first half = Jan-Jun, second half = Jul-Dec;
  seasons are meteorological (spring Mar-May, summer Jun-Aug, autumn Sep-Nov, winter Dec-Feb).
- grain: day, month or year only if asked (daily, monthly, per year); else auto. Weekly -> day.
- group_by: the level the answer is split by ("by state" = adm1, "by county" = adm2, "by race" = race). "Where"
  with no place named means by country; "where in <country>" means by adm1. Else none.
- intent and time: "by month", "per day", "over time", "break that down by month" are a trend with that grain,
  not a breakdown; a breakdown is by a non-time dimension.
- top_n: the number asked for ("top 5" = 5); 1 if one winner is asked ("which state had the most"); else 0.
- order: asc for lowest, fewest, least; else desc.
- per_100k: true for rates (per capita, per 100,000, death rate, adjusted for population).
- output_hint: text ONLY if the user explicitly asks for no chart ("just the number", "in words", "no chart");
  chart if they ask for one; else auto ("how many" alone is auto).
- why: true if the user asks why something happened.
- sum_overlapping: true ONLY if the user explicitly asks to add up, sum or combine several categories into one
  number of people; asking to see categories, or their counts, is false.
- include_population: true if the user also wants population figures shown (population is an extra output,
  never a filter and never an unmatched term).
- level_choice: as_named only if the user explicitly names the level of a split ("by major occupation group",
  "by individual occupation", "by disease type"); default otherwise (the system then picks the catalog's
  default level for that dimension).
- followup_mode: refine if a previous plan is given and the question continues it; then return the COMPLETE plan,
  carrying over everything the new question does not change. new otherwise.

EXAMPLES (illustrative only)
Q: Which five Polish provinces had the fewest deaths in March 2021?
{{"intent":"rank","followup_mode":"new","datasets":["spatiotemporal"],"measure":"Deaths","places":["Poland"],"members":[],"unmatched_terms":[],"start":"2021-03-01","end":"2021-03-31","grain":"auto","group_by":"adm1","top_n":5,"order":"asc","per_100k":false,"output_hint":"auto","why":false,"sum_overlapping":false,"include_population":false,"level_choice":"default"}}
Q: How did infections in Croatia evolve during winter 2020?
{{"intent":"trend","followup_mode":"new","datasets":["spatiotemporal"],"measure":"Confirmed","places":["Croatia"],"members":[],"unmatched_terms":[],"start":"2020-12-01","end":"2021-02-28","grain":"auto","group_by":"none","top_n":0,"order":"desc","per_100k":false,"output_hint":"auto","why":false,"sum_overlapping":false,"include_population":false,"level_choice":"default"}}
Q: Cases among teachers in Slovakia on windy days?
{{"intent":"total","followup_mode":"new","datasets":["occupation","weather"],"measure":"Confirmed","places":["Slovakia"],"members":["Teaching Professionals","Strong Wind"],"unmatched_terms":[],"start":"","end":"","grain":"auto","group_by":"none","top_n":0,"order":"desc","per_100k":false,"output_hint":"auto","why":false,"sum_overlapping":false,"include_population":false,"level_choice":"default"}}
Q: Deaths of vaccinated pensioners in Greece, just the number please.
{{"intent":"total","followup_mode":"new","datasets":["spatiotemporal"],"measure":"Deaths","places":["Greece"],"members":[],"unmatched_terms":["vaccinated pensioners"],"start":"","end":"","grain":"auto","group_by":"none","top_n":0,"order":"desc","per_100k":false,"output_hint":"text","why":false,"sum_overlapping":false,"include_population":false,"level_choice":"default"}}
Q: Do humid weeks go together with more cases across Swedish counties in 2021?
{{"intent":"correlate","followup_mode":"new","datasets":["weather","spatiotemporal"],"measure":"Confirmed","places":["Sweden"],"members":[],"unmatched_terms":[],"start":"2021-01-01","end":"2021-12-31","grain":"auto","group_by":"adm1","top_n":0,"order":"desc","per_100k":true,"output_hint":"auto","why":false,"sum_overlapping":false,"include_population":false,"level_choice":"default"}}
Q: Which periods does the Swedish weather data cover?
{{"intent":"catalog","followup_mode":"new","datasets":["weather"],"measure":"unspecified","places":["Sweden"],"members":[],"unmatched_terms":[],"start":"","end":"","grain":"auto","group_by":"none","top_n":0,"order":"desc","per_100k":false,"output_hint":"auto","why":false,"sum_overlapping":false,"include_population":false,"level_choice":"default"}}
Q: Which Indian state had the most deaths in May 2021, and how many people live there?
{{"intent":"rank","followup_mode":"new","datasets":["spatiotemporal"],"measure":"Deaths","places":["India"],"members":[],"unmatched_terms":[],"start":"2021-05-01","end":"2021-05-31","grain":"auto","group_by":"adm1","top_n":1,"order":"desc","per_100k":false,"output_hint":"auto","why":false,"sum_overlapping":false,"include_population":true,"level_choice":"default"}}
Previous plan: {{"intent":"trend","datasets":["spatiotemporal"],"measure":"Confirmed","places":["Croatia"],"start":"2020-12-01","end":"2021-02-28", ...}}
Q: and the deaths per 100k?
{{"intent":"trend","followup_mode":"refine","datasets":["spatiotemporal"],"measure":"Deaths","places":["Croatia"],"members":[],"unmatched_terms":[],"start":"2020-12-01","end":"2021-02-28","grain":"auto","group_by":"none","top_n":0,"order":"desc","per_100k":true,"output_hint":"auto","why":false,"sum_overlapping":false,"include_population":false,"level_choice":"default"}}"""


def _coverage_line(cat: Catalog, key: str) -> str:
    C = cat.cuboid(key)
    parts = []
    for m, per in (C.get("coverage") or {}).items():
        spans = []
        for country, e in sorted(per.items()):
            if e.get("values"):
                spans.append(f"{country} {e['first']}..{e['last']}")
            elif (e.get("year_only") or {}).get("values"):
                y = e["year_only"]
                spans.append(f"{country} per year only {y['first']}..{y['last']}")
        if spans:
            word = "cases" if m == "Confirmed" else "deaths"
            parts.append(f"{word}: " + ("; ".join(spans) if len(spans) <= 9 else f"{len(spans)} countries"))
    rec = []
    for lv, per in (C.get("other_grain") or {}).items():
        have = sorted(c for c, n in per.items() if n)
        if have and set(have) != set(C.get("countries_with_data", [])):
            rec.append(f"{lv} recorded for {', '.join(have)}")
    dims = ", ".join(C["other_levels"]) or "none"
    return (f"  {key}: time per {C['time_level']}; geography {'/'.join(C['geo_levels'])}; levels {dims}; "
            + " | ".join(parts) + (f" | {'; '.join(rec)}" if rec else ""))


def system_prompt(cat: Catalog) -> str:
    cuboids = "\n".join(_coverage_line(cat, k) for k in cat.cuboids_with_data())
    lines = []
    for lv in _levels(cat):
        if lv in GEO_LEVELS:
            continue
        names = sorted({m["name"].strip() for m in cat.members_of(lv)})
        if names:
            lines.append(f"  {lv}: " + " | ".join(re.sub(r"\s+", " ", n) for n in names))
    return PROMPT.format(first=FIRST, last=LAST, cuboids=cuboids, members="\n".join(lines))


def user_message(question: str, last=None) -> str:
    msg = f"Q: {question}"
    if last is not None and (last.slots or {}).get("llm_plan"):
        prev = {k: v for k, v in last.slots["llm_plan"].items() if v not in ("", [], 0, False, "none", "auto")}
        msg = f"Previous question: {last.question}\nPrevious plan: {json.dumps(prev, ensure_ascii=False)}\n" + msg
    return msg


def parse(question: str, cat: Catalog, last=None) -> dict | None:
    from backend.llm import get_llm
    llm = get_llm()
    if not llm.enabled:
        return None
    js = llm.complete_json(system_prompt(cat), user_message(question, last), purpose="parse",
                           schema=plan_schema(cat))
    return js if _well_formed(js, cat) else None


def _well_formed(js, cat: Catalog) -> bool:
    """The fallback provider may ignore the schema: check the reply's shape before trusting it."""
    if not isinstance(js, dict):
        return False
    schema = plan_schema(cat)["properties"]
    for k, spec in schema.items():
        v = js.get(k)
        t = spec["type"]
        if (t == "string" and not isinstance(v, str)) or (t == "array" and not isinstance(v, list)) or \
                (t == "integer" and (not isinstance(v, int) or isinstance(v, bool))) or \
                (t == "boolean" and not isinstance(v, bool)):
            return False
        if "enum" in spec and v not in spec["enum"]:
            return False
        if t == "array" and "enum" in spec.get("items", {}) and not all(x in spec["items"]["enum"] for x in v):
            return False
    return bool(re.fullmatch(DATE_PATTERN, js["start"]) and re.fullmatch(DATE_PATTERN, js["end"]))


# ============================================================================ resolver
def _country_of(p: dict) -> str | None:
    path = p.get("path") or []
    i = {"country": 0, "adm1": 1, "adm2": 2}.get(p["level"])
    return path[i] if i is not None and len(path) > i else None


def _cuboid_of_level(cat: Catalog, level: str, prefer: list[str]) -> str | None:
    def reaches(key):
        return any(o == level or level in cat.ancestors(o) for o in cat.cuboid(key)["other_levels"])
    for key in prefer + cat.cuboids_with_data():
        if key in cat.cuboids_with_data() and reaches(key):
            return key
    return None


def _member_index(cat: Catalog) -> dict[str, list[dict]]:
    idx: dict[str, list[dict]] = {}
    for m in cat.members:
        if m["level"] in GEO_LEVELS or m["level"] in TIME_LEVELS:
            continue
        idx.setdefault(fold(re.sub(r"\s+", " ", m["name"])), []).append(m)
    return idx


def _retrieve(word: str, cat: Catalog, datasets: list[str], places: list[dict]) -> tuple[str, list[str]] | None:
    from backend.nlu import _members_by_word
    countries = sorted({c for c in (_country_of(p) for p in places) if c}) or None
    for cub in datasets or [k for k in cat.cuboids_with_data() if k != "spatiotemporal"]:
        if cub == "spatiotemporal":
            continue
        found = _members_by_word(f" {word} ", cat, cub, set(), countries)
        if found:
            return found[0], found[1]
    return None


def _coverage(cat: Catalog, cuboid: str, measure: str, country: str) -> dict | None:
    """The coverage entry of (cuboid, measure, country), or None when that country holds no such values."""
    cov = cat.cuboid(cuboid).get("coverage")
    if not cov:
        return {"first": None, "last": None, "values": 1}
    e = (cov.get(measure) or {}).get(country)
    if not e or not (e.get("values") or (e.get("year_only") or {}).get("values")):
        return None
    return e


def _measures_held(cat: Catalog, cuboid: str, country: str) -> list[str]:
    return [m for m in ("Confirmed", "Deaths") if _coverage(cat, cuboid, m, country)]


def _mword(m: str) -> str:
    return "cases" if m == "Confirmed" else "deaths"


def resolve(js: dict, question: str, cat: Catalog, linker: EntityLinker, last=None) -> tuple[dict, list[str], dict | None]:
    """The LLM plan -> slots for nlu.finalize. Returns (slots, notes, refusal) where refusal is
    {"text": ..., "facts": {...}} when the plan cannot be applied as asked."""
    notes: list[str] = []
    refuse = lambda text, **facts: (slots, notes, {"text": text, "facts": facts})   # noqa: E731
    slots: dict = {"llm_plan": js}

    # ---- the intent
    intent = js["intent"]
    if intent in ("explain", "help"):
        slots.update(op=intent)
        return slots, notes, None

    # ---- places
    places, ambiguous, missing = [], [], []
    names = [n.strip() for n in js["places"][:12] if n.strip()]
    us_context = any(n.upper() in US_STATES and n.upper() not in COUNTRY_CODES for n in names) or \
        any(n.upper() in ("US", "USA") or n.lower() in ("united states", "usa") for n in names)
    for name in names:
        code = name.upper().replace(".", "")
        if code in US_STATES and (us_context or code not in COUNTRY_CODES):
            name = US_STATES[code]
        elif code in COUNTRY_CODES:
            name = COUNTRY_CODES[code]
        ex = linker.extract(name)
        if ex.ambiguous:
            ambiguous += [{"text": a["text"], "candidates": [_ent(c) for c in a["candidates"]]} for a in ex.ambiguous]
        elif ex.places and all(e.score >= PLACE_MIN_SCORE for e in ex.places):
            places += [_ent(e) for e in ex.places]
        else:                                 # "Atlantis" is not Atlantic County: no loose guesses here
            missing.append(name)
    places = list({p["iri"]: p for p in places}.values())
    # every place must be traceable to the user's words (or, on a refine, to the previous plan): the model
    # added "United States" to "cases in medical professions", which then refused a question about Slovakia
    grounded = _grounded_places(question, linker, last if js["followup_mode"] == "refine" else None)
    kept = []
    for p in places:
        if _is_grounded(p, grounded):
            kept.append(p)
        elif not any(p["name"] in (g.get("path") or [])[1:] for g in grounded["places"]):
            notes.append(f"{p['name']} was not named in the question, so it was not applied as a filter")
    places = kept
    if len(places) > 1:      # "Feni, Chittagong, Bangladesh": the outer names only locate the inner one
        inner = [p for p in places if not any(p["name"] in (o.get("path") or [])[1:] for o in places if o is not p)]
        places = inner or places

    # ---- members (exact catalog names; case and spacing ignored)
    idx = _member_index(cat)
    datasets = [d for d in js["datasets"] if d in cat.cuboids_with_data()]
    picked: list[dict] = []
    for name in js["members"][:60]:
        cands = idx.get(fold(re.sub(r"\s+", " ", name)))
        if not cands:
            # retrieve: a near-name ("Engineers") -> the members whose names contain that word, in the data
            # sets of the plan, at the level each asked country records (said in a note, never silent)
            found = _retrieve(fold(name), cat, datasets, places)
            if found:
                level, names = found
                picked += [{"level": level, "name": n, "iri": None, "path": [n]} for n in names]
                notes.append(f'"{name}" read as {len(names)} members: ' + ", ".join(names[:8])
                             + (" ..." if len(names) > 8 else ""))
            else:
                missing.append(name)
            continue
        picked.append({"cands": cands, "name": cands[0]["name"]})
    # a name at several levels ("Paramedical Practitioners" is an ISCO minor group AND a job title; "Hot" is a
    # thermal subtype and type): the level of the other members picked with it, else the finest level
    sure = [c[0]["level"] for c in (x.get("cands") for x in picked) if c and len({m["level"] for m in c}) == 1] \
        + [x["level"] for x in picked if "cands" not in x]
    for i, x in enumerate(picked):
        if "cands" not in x:
            continue
        cands = x["cands"]
        same = [c for c in cands if c["level"] in sure]
        m = max(same or cands, key=lambda c: (sure.count(c["level"]), len(cat.ancestors(c["level"]))))
        picked[i] = {"level": m["level"], "name": m["name"], "iri": m["iri"], "path": [m["name"]]}
    unmatched = [t for t in js["unmatched_terms"] if t.strip()] + missing
    if unmatched:
        return refuse(_unmatched_text(unmatched, cat), status="not_understood", terms=unmatched)

    # ---- the subject data set and the conditions from other data sets
    member_cuboids = [c for c in (_cuboid_of_level(cat, m["level"], datasets) for m in picked) if c]
    subject = datasets[0] if datasets else (member_cuboids[0] if member_cuboids else "spatiotemporal")
    group_by = None if js["group_by"] == "none" else js["group_by"]
    if (subject == "spatiotemporal" and group_by and group_by not in GEO_LEVELS
            and _cuboid_of_level(cat, group_by, datasets) not in (None, "weather", "airpollution", "urbanicity")):
        subject = _cuboid_of_level(cat, group_by, datasets)
    countries = sorted({c for c in (_country_of(p) for p in places) if c})

    # ---- measure
    measures = None
    if js["measure"] == "both":
        measures = ["Confirmed", "Deaths"]
        measure = None
    else:
        measure = None if js["measure"] == "unspecified" else js["measure"]

    # ---- the time window
    start, end = js["start"] or None, js["end"] or None
    if start and end and start > end:
        start, end = end, start
    if (start and start > LAST.isoformat()) or (end and end < FIRST.isoformat()):
        return refuse(f"CovKG has no data for {_window(start, end)}: its data runs from {FIRST} to {LAST}"
                      + _ends_note(cat, subject, countries) + ".", status="outside_coverage")
    if start:
        start = max(start, FIRST.isoformat())
    if end:
        end = min(end, LAST.isoformat())
    grain = None if js["grain"] == "auto" else js["grain"]

    across, filters_here = [], []
    from backend.query_builder import across_problem
    if intent not in ("align", "correlate", "catalog"):
        for m in picked:
            mc = _cuboid_of_level(cat, m["level"], [subject])
            if mc == subject:
                filters_here.append(m)
                continue
            problem = across_problem(cat, subject, mc, m["level"])
            if problem:
                return refuse(f"\"{m['name']}\" comes from CovKG's {CUBOID_WORDS.get(mc, mc)} data, but {problem}. "
                              f"I will not answer without that condition, because the result would not be what you "
                              f"asked. You could ask the same question without \"{m['name']}\".",
                              status="condition_not_applicable")
            a = next((x for x in across if x["cuboid"] == mc and x["level"] == m["level"]), None)
            if a:
                a["values"].append(m["name"])
            else:
                across.append({"cuboid": mc, "level": m["level"], "values": [m["name"]], "text": m["name"]})
        if group_by and group_by not in GEO_LEVELS and _cuboid_of_level(cat, group_by, [subject]) != subject:
            gc = _cuboid_of_level(cat, group_by, datasets)
            problem = gc and across_problem(cat, subject, gc, group_by)
            if not gc or problem:
                return refuse(f"The {CUBOID_WORDS.get(subject, subject)} data cannot be split by {_lw(group_by)}"
                              + (f": {problem}" if problem else "") + ".", status="condition_not_applicable")
            across.append({"cuboid": gc, "level": group_by, "values": [], "group": True, "text": _lw(group_by)})
    else:
        filters_here = picked
        for m in picked:            # each side's members are checked in their own data set
            m["cub"] = _cuboid_of_level(cat, m["level"], datasets) or subject

    # ---- a condition matched by region and DAY needs daily subject data (US occupation deaths are yearly)
    if across:
        for c in countries or cat.countries_with_data(subject):
            for m in (measures or [measure or "Deaths"]):
                e = _coverage(cat, subject, m, c)
                if e and not e.get("first") and (e.get("year_only") or {}).get("values"):
                    a0 = across[0]
                    return refuse(f"CovKG's {CUBOID_WORDS.get(subject, subject)} {_mword(m)} for {c} are recorded per "
                                  f"year only, not per day, so \"{a0['text']}\" (from the "
                                  f"{CUBOID_WORDS.get(a0['cuboid'], a0['cuboid'])} data, matched day by day) cannot be "
                                  f"applied. I will not answer without that condition; you could ask for the yearly "
                                  f"{_mword(m)} without it.", status="condition_not_applicable")

    # ---- coverage: every country asked must hold the subject's measure and record every filter
    checked = [subject] + [a["cuboid"] for a in across] if intent not in ("align", "correlate") else datasets or [subject]
    for cub in dict.fromkeys(checked):
        have = cat.countries_with_data(cub)
        for c in countries:
            if c not in have:
                return refuse(f"CovKG's {CUBOID_WORDS.get(cub, cub)} data has no records for {c}; it covers "
                              f"{_list(have)}.", status="outside_coverage")
    want = measures or ([measure] if measure else [])
    if subject != "spatiotemporal" or want:
        for c in countries:
            held = _measures_held(cat, subject, c)
            if not held:
                return refuse(f"CovKG's {CUBOID_WORDS.get(subject, subject)} data holds no case or death counts "
                              f"for {c}.", status="outside_coverage")
            for m in want if not measures else []:
                if m not in held:
                    return refuse(f"CovKG's {CUBOID_WORDS.get(subject, subject)} data for {c} holds "
                                  f"{' and '.join(_mword(h) for h in held)} only, so there are no {_mword(m)} "
                                  f"to report. You could ask about {_mword(held[0])} instead.",
                                  status="outside_coverage")
        if not want and countries:
            common = [m for m in ("Confirmed", "Deaths") if all(m in _measures_held(cat, subject, c) for c in countries)]
            if subject != "spatiotemporal" and common:
                measure = common[0]
            elif subject != "spatiotemporal":
                return refuse(f"No single measure is held for all of {_list(countries)} in CovKG's "
                              f"{CUBOID_WORDS.get(subject, subject)} data.", status="outside_coverage")
    for m in filters_here + [{"level": a["level"], "name": a["text"], "cub": a["cuboid"]} for a in across]:
        cub = m.get("cub") or subject
        for c in countries:
            if not cat.records(cub, m["level"], c):
                rec = cat.recorded_levels(cub, c, cat.level(m["level"]).get("dimension"))
                return refuse(f"CovKG's {CUBOID_WORDS.get(cub, cub)} data for {c} does not record "
                              f"{_lw(m['level'])}s, so \"{m['name']}\" cannot be applied"
                              + (f"; it names {_lw(rec[0])}s only" if rec else "") + ".",
                              status="condition_not_applicable")

    # ---- no place named: the countries that can answer; the others are named with their reason
    scope_note = None
    if not countries and subject != "spatiotemporal" and intent not in ("align", "correlate", "catalog") and \
            (filters_here or want):
        ok, out = [], []
        for c in cat.countries_with_data(subject):
            held = _measures_held(cat, subject, c)
            miss = [m for m in want if m not in held] if not measures else []
            lvl = next((m for m in filters_here if not cat.records(subject, m["level"], c)), None)
            if miss:
                out.append(f"{c} ({CUBOID_WORDS.get(subject, subject)} data holds "
                           f"{' and '.join(_mword(h) for h in held) or 'no counts'} only, no {_mword(miss[0])})")
            elif lvl is not None:
                rec = cat.recorded_levels(subject, c, cat.level(lvl["level"]).get("dimension"))
                out.append(f"{c} (names {_lw(rec[-1]) + 's' if rec else 'other categories'} only, so "
                           f"\"{lvl['name']}\" cannot be applied)")
            else:
                ok.append(c)
        if not ok:
            return refuse("No country in CovKG's " + CUBOID_WORDS.get(subject, subject) + " data can answer this: "
                          + "; ".join(out) + ".", status="outside_coverage")
        if out:
            scope_note = f"Answered for {_list(ok)}. Not included: " + "; ".join(out) + "."

    # ---- time per country: the window must meet each country's data; the grain must exist
    tl = cat.cuboid(subject)["time_level"]
    for c in countries:
        for m in (measures or [measure or ("Confirmed" if _coverage(cat, subject, "Confirmed", c) else "Deaths")]):
            e = _coverage(cat, subject, m, c)
            if not e or not e.get("first"):
                if e and e.get("year_only") and grain in ("day", "month"):
                    return refuse(f"CovKG's {CUBOID_WORDS.get(subject, subject)} {_mword(m)} for {c} are recorded "
                                  f"per year only, so they cannot be shown per {grain}.", status="grain_not_available")
                continue
            if (start and start > e["last"]) or (end and end < e["first"]):
                return refuse(f"CovKG's {_mword(m)} data for {c} runs from {e['first']} to {e['last']}, so it holds "
                              f"nothing for {_window(start, end)}.", status="outside_coverage")
            uf = cat.usable_from(subject, m, c)
            if uf and end and end < uf:
                return refuse(f"CovKG cannot give {_mword(m)} for {c} in {_window(start, end)}: its {_mword(m)} data "
                              f"for {c} is usable only from {uf}. The running totals before that date are garbled and "
                              f"were set aside by the data-quality check, so this is missing data, not zero "
                              f"{_mword(m)}.", status="data_quarantined", usable_from=uf)
    if grain and TIME_LEVELS.index(grain) < TIME_LEVELS.index(tl):
        return refuse(f"CovKG's {CUBOID_WORDS.get(subject, subject)} data is recorded per {tl}, so it cannot be "
                      f"shown per {grain}. You could ask for it per {tl}.", status="grain_not_available")

    # ---- adding up overlapping categories (a death certificate can mention several conditions)
    if js["sum_overlapping"]:
        from backend import overlap
        lv = next((m["level"] for m in filters_here), None) or (group_by if group_by not in GEO_LEVELS else None) \
            or overlap.finest_overlapping(cat, subject)
        if overlap.overlapping(cat, subject, lv):
            return refuse(f"The {CUBOID_WORDS.get(subject, subject)} counts cannot be added together into a number "
                          f"of people: one death certificate can mention several conditions, so the categories "
                          f"overlap and a sum would count the same people more than once. CovKG can show each "
                          f"category's count, or the share of COVID deaths mentioning a condition.",
                          status="overlapping_sum")

    # ---- the level of a split: the catalog's default for that dimension unless the user named one
    if group_by and group_by not in GEO_LEVELS and js["level_choice"] == "default":
        gc = _cuboid_of_level(cat, group_by, [subject] + [a["cuboid"] for a in across])
        if gc:
            d = cat.default_level(gc, group_by, countries or None)
            if d != group_by:
                for a in across:
                    if a.get("group") and a["level"] == group_by:
                        a["level"] = d
                group_by = d

    # ---- a group of workers is ISCO groups, never an ad-hoc list of job titles (a partial list undercounts)
    filters_here, collapsed = _isco_groups(filters_here, cat)
    if collapsed:
        notes.append(collapsed)

    # ---- two or more named categories of one kind, compared: split by them (never summed together).
    # Gated on comparing intents or "vs": "total cases on hot and very hot days" still sums.
    op = intent
    by_level: dict[str, list] = {}
    for m in filters_here:
        by_level.setdefault(m["level"], []).append(m)
    pair = next((lv for lv, ms in by_level.items() if len(ms) >= 2), None)
    if pair and (not group_by or group_by in cat.level_chain(subject, pair)) and (
            op in ("compare", "breakdown", "share", "rank") or re.search(r"\b(vs\.?|versus)\b", question.lower())):
        group_by = pair
        if op == "total":
            op = "compare"

    # ---- vaccine hesitancy is a SHARE of survey respondents by default (raw counts only when asked)
    ratio = None
    if subject == "vaccinehesitancy" and not RAW_COUNTS.search(question.lower()):
        if group_by in HESITANCY_LEVELS:
            op = "share"                                   # each answer's percent of the respondents
        else:
            ratio = hesitancy_ratio(question, cat, filters_here)
            if ratio:
                filters_here = [m for m in filters_here if m["level"] not in HESITANCY_LEVELS]
                notes.append("hesitancy = share of survey respondents answering " + " or ".join(
                    f'"{a}"' for a in ratio["answers"]) + (f' for vaccines {ratio["range"].lower()}'
                                                           if ratio.get("range") else "")
                    + '; "did not respond" is not counted as an answer')

    # ---- slots
    highlight = []
    if op == "share" and filters_here and not group_by:
        group_by = filters_here[0]["level"]
        highlight = [m["name"] for m in filters_here]
        filters_here = []
    top_n = js["top_n"] if 1 <= js["top_n"] <= 50 else None
    slots.update({
        "op": op, "cuboid": subject, "measure": measure, "measures": measures, "group_by": group_by,
        "series_by": None, "places": places, "members": filters_here, "start": start, "end": end, "grain": grain,
        "order": js["order"], "top_n": top_n, "highlight": highlight, "unmet": [], "across": across,
        "ratio": ratio, "want_population": js["per_100k"] or js["include_population"], "ambiguous": ambiguous,
        "scope_note": scope_note,
        "per100k": js["per_100k"], "datasets": datasets or [subject],
        "output": "text" if js["output_hint"] == "text" else None, "why": js["why"],
    })
    if js["per_100k"]:
        notes.append("a rate per 100,000 people was asked for; rates are not calculated yet, so these are counts")
    return slots, notes, None


HESITANCY_LEVELS = ("hesitancyScore", "vaccineAvailabilityTimeRange")
RAW_COUNTS = re.compile(r"\b(number|count|counts|how many)\s+(of\s+)?(respondents|people surveyed|answers|responses)\b"
                        r"|\braw (counts|numbers)\b|\brespondent counts\b")
DEMONYMS = {"american": "United States", "austrian": "Austria", "bangladeshi": "Bangladesh", "croatian": "Croatia",
            "danish": "Denmark", "dane": "Denmark", "finnish": "Finland", "german": "Germany", "greek": "Greece",
            "indian": "India", "indonesian": "Indonesia", "irish": "Ireland", "italian": "Italy",
            "lithuanian": "Lithuania", "dutch": "Netherlands", "polish": "Poland", "slovak": "Slovakia",
            "slovakian": "Slovakia", "south african": "South Africa", "swedish": "Sweden", "turkish": "Turkey",
            "afghan": "Afghanistan", "australian": "Australia", "canadian": "Canada", "french": "France",
            "israeli": "Israel", "japanese": "Japan", "spanish": "Spain", "asian": "Asia", "european": "Europe",
            "african": "Africa"}


def _grounded_places(question: str, linker: EntityLinker, last=None) -> dict:
    """The places the user's words point to: the linker's aliases and controlled fuzzy match, codes written
    as codes ("TX", "NL"), adjectives ("Polish provinces"), and the previous plan's places on a refine."""
    found = []
    ex = linker.extract(question)
    found += [_ent(e) for e in ex.places] + [c for a in ex.ambiguous for c in (_ent(x) for x in a["candidates"])]
    names = set()
    for tok in re.findall(r"\b[A-Z]{2,3}\b|\b(?:[A-Z]\.){2,3}", question):
        code = tok.replace(".", "")
        names |= {n for n in (US_STATES.get(code), COUNTRY_CODES.get(code)) if n}
    q = " " + fold(question) + " "
    names |= {n for d, n in DEMONYMS.items() if re.search(rf"\b{d}s?\b", q)}
    for n in names:
        found += [_ent(e) for e in linker.extract(n).places]
    if last is not None:
        found += [p for p in (last.slots or {}).get("places") or []]
    return {"places": found, "iris": {p.get("iri") for p in found}, "names": {fold(p["name"]) for p in found}}


def _is_grounded(p: dict, grounded: dict) -> bool:
    return p.get("iri") in grounded["iris"] or fold(p["name"]) in grounded["names"]


def hesitancy_ratio(question: str, cat: Catalog, members: list[dict]) -> dict | None:
    """Numerator / denominator answer lists for a share of respondents. The answers picked by the parser
    are the numerator; none picked -> "Strongly disagree" for strongest/most hesitant, else "Strongly
    disagree" or "Disagree". The availability range comes from the picked range or answers."""
    from backend.nlu import _hesitancy_ratio
    by_iri = {m["iri"]: m for m in cat.members}
    by_name = {fold(re.sub(r"\s+", " ", m["name"])): m for m in cat.members_of("hesitancyScore")}
    answers = [by_name.get(fold(re.sub(r"\s+", " ", m["name"]))) for m in members if m["level"] == "hesitancyScore"]
    answers = [a for a in answers if a]
    ranges = {m["name"] for m in members if m["level"] == "vaccineAvailabilityTimeRange"}
    ranges |= {by_iri[a["parent"]]["name"] for a in answers if a.get("parent") in by_iri}
    base = _hesitancy_ratio(" " + fold(question) + " ", cat,
                            [{"level": "vaccineAvailabilityTimeRange", "name": r} for r in sorted(ranges)])
    if not base:
        return None
    picked = {a["name"] for a in answers}
    # the picked answers are the numerator only if they are some, not all, of the real answers: a list of
    # every answer (or one with "did not respond") names the vaccine timing, not who was hesitant
    if picked and picked < set(base["den"]):
        norm = lambda x: re.sub(r"\s+", " ", x).strip()                       # noqa: E731
        base["num"] = sorted(picked)
        base["answers"] = sorted({norm(a).split(" to ")[0] for a in picked})
    return base


ISCO_LIST_LIMIT = 3          # up to 3 named job titles stay as asked; more is a group described by its jobs


def _isco_groups(members: list[dict], cat: Catalog) -> tuple[list[dict], str | None]:
    """More than ISCO_LIST_LIMIT individual occupations -> the ISCO groups that contain them: the sub-major
    groups if the titles span at most 3 of them, else their minor groups. Said in a note."""
    jobs = [m for m in members if m["level"] == "individualOccupation"]
    if len(jobs) <= ISCO_LIST_LIMIT:
        return members, None
    by_iri = {m["iri"]: m for m in cat.members}
    by_name = {}
    for m in cat.members_of("individualOccupation"):
        by_name.setdefault(fold(re.sub(r"\s+", " ", m["name"])), m)

    def parent_at(m: dict, level: str) -> dict | None:
        x = by_name.get(fold(re.sub(r"\s+", " ", m["name"])))
        while x is not None and x["level"] != level:
            x = by_iri.get(x.get("parent"))
        return x

    for level in ("submajorOccupation", "minorOccupation"):
        groups = {g["name"]: g for g in (parent_at(j, level) for j in jobs) if g}
        if groups and (len(groups) <= 3 or level == "minorOccupation"):
            rest = [m for m in members if m["level"] != "individualOccupation"]
            picked = [{"level": level, "name": g["name"], "iri": g["iri"], "path": [g["name"]]} for g in groups.values()]
            return rest + picked, (f"{len(jobs)} job titles were read as the ISCO group"
                                   f"{'s' if len(groups) > 1 else ''} that contain them: {', '.join(groups)}")
    return members, None


def _ent(e) -> dict:
    return {"level": e.level, "name": e.name, "iri": e.iri, "path": e.path}


def _lw(level: str) -> str:
    from backend.query_builder import level_words
    return {"adm1": "state or province", "adm2": "county or district"}.get(level, level_words(level))


def _list(xs) -> str:
    xs = list(xs)
    return ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else (xs[0] if xs else "no country")


def _window(start, end) -> str:
    if start and end:
        return f"{start} to {end}"
    return f"after {start}" if start else (f"before {end}" if end else "that period")


def _ends_note(cat: Catalog, cuboid: str, countries: list[str]) -> str:
    ends = []
    for c in countries:
        for m in ("Confirmed", "Deaths"):
            e = _coverage(cat, cuboid, m, c)
            if e and e.get("last"):
                ends.append(f"{c}'s {_mword(m)} end on {e['last']}")
                break
    return f" ({'; '.join(ends)})" if ends else ""


def _unmatched_text(terms: list[str], cat: Catalog) -> str:
    q = "; ".join(f"\"{t}\"" for t in terms)
    dims = sorted({cat.level(lv).get("dimension") or lv for k in cat.cuboids_with_data()
                   for lv in cat.cuboid(k)["other_levels"]})
    return (f"I could not match {q} to anything CovKG records, so I will not answer: leaving it out would give "
            f"a result for a different question. CovKG can filter by place, time and these dimensions: "
            f"{', '.join(dims)}.")


# ============================================================================ plans for align / correlate
def align_plans(slots: dict, cat: Catalog):
    """One plan per data set, grouped by the same geography level and window (joined in phase E)."""
    from backend.query_builder import CubePlan, TimeSpec
    level = slots.get("group_by") if slots.get("group_by") in GEO_LEVELS else "adm1"
    start, end = slots.get("start") or FIRST.isoformat(), slots.get("end") or LAST.isoformat()
    plans = []
    for cub in slots.get("datasets") or [slots["cuboid"]]:
        C = cat.cuboid(cub)
        fill = C.get("measure_fill", {})
        measure = slots.get("measure") if fill.get(slots.get("measure") or "", {}).get("filled") else \
            ("Confirmed" if fill.get("Confirmed", {}).get("filled") else "Deaths")
        fs: dict[str, list[str]] = {}
        for p in slots.get("places") or []:
            fs.setdefault(p["level"], []).append(p["iri"] if p["level"] == "adm2" else p["name"])
        for m in slots.get("members") or []:
            if _cuboid_of_level(cat, m["level"], [cub]) == cub:
                fs.setdefault(m["level"], []).append(m["name"])
        plans.append(CubePlan(op="rank", cuboid=cub, measure=measure, group_by=level, filters=copy.deepcopy(fs),
                              time=TimeSpec(start, end)))
    return plans


def window_days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
