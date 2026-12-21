"""
NATURAL-LANGUAGE UNDERSTANDING: question text -> dialogue SLOTS -> validated CubePlan(s).

Two layers, deliberately (as in the prototype):
  1. deterministic rules (always run, ~1 ms): the EntityLinker finds places, members, measure and
     dates; keyword rules find the operation, the dimension asked for ("by race"), order and top N;
  2. the LLM parser (phase D, backend/parser.py), tried first when a key is set: a structured plan
     (native structured outputs), resolved against the catalog and validated; a restriction it cannot
     apply refuses the question. The rules answer when the LLM is off or fails. (merge_llm below is the
     older gap-filling layer, kept for its guard tests.)
The LLM never writes SPARQL and never sees data: it fills in a form; templates build the query.

The SLOTS (a plain dict) are the dialogue state that memory stores and follow-ups merge:
    op, cuboid, measure, group_by, series_by, places [{level,name,iri}], members [{level,name,iri}],
    start, end, grain, order, top_n
to_plans(slots) compiles them into CubePlans (usually one; a comparison of places at different
levels, "Bavaria vs Italy", becomes one plan per place).
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field

from backend.catalog import Catalog
from backend.entities import FIRST, LAST, GEO_LEVELS, EntityLinker, Extraction, fold
from backend.llm import get_llm
from backend.query_builder import CubePlan, TimeSpec

OPS = ("rank", "trend", "compare", "share", "breakdown", "profile", "total", "explain", "help")

RULES = [   # ordered: first match wins
    ("help", r"^\s*(help|\?)\s*$|\b(what can you( do)?|what (kind of )?questions|examples?|how do i use)\b"),
    ("share", r"\b(share|proportion|percentage|percent|pie|fraction)\b"),
    ("compare", r"\b(compare|comparison|vs\.?|versus|against|difference between|relative to)\b"),
    ("trend", r"\b(trend|over time|evolution|evolve\w*|develop\w*|timeline|curve|time series|daily|weekly|monthly|"
              r"yearly|per (day|week|month|year)|by (day|month|year)|each (day|month)|how did|change[sd]?|waves?|peak\w*)\b"),
    ("rank", r"\b(top|highest|most|max|maximum|lowest|least|fewest|rank\w*|worst|best|biggest|largest|smallest|"
             r"leading|strongest|weakest|which (country|countries|state|states|county|counties|region|regions|"
             r"province|provinces|district|districts))\b"),
    ("total", r"\b(how many|number of|total|count of|sum of|amount of)\b"),
    ("profile", r"\b(tell me about|profile|summary|overview|situation in)\b"),   # "what about X?" = follow-up cue
]
# "the district with max ...", "which state has the most ...": one winner asked for
ONE_WINNER = (r"\b(the|which|what)\s+(\w+\s+)?(country|state|province|region|district|county|level|place)\s+"
              r"(with|has|had|having|saw|recorded)\s+(the\s+)?(max|maximum|most|highest|largest|biggest)\b")
BOTH_MEASURES = r"\b(cases?|confirmed|infections?)\b.*\b(and|or|and/or)\b.*\b(deaths?|died|fatalit\w+)\b|" \
                r"\b(deaths?|died)\b.*\b(and|or|and/or)\b.*\b(cases?|confirmed|infections?)\b"
# Vaccine-hesitancy vocabulary: what "hesitancy" means among the survey answers (documented interpretation)
HESITANT_ANSWERS = {"strong": ["Strongly disagree"], "any": ["Strongly disagree", "Disagree"]}
NON_ANSWERS = ("Did not respond",)
GROUP_WORDS = [("continent", r"\bcontinents?\b"), ("country", r"\bcountr(y|ies)\b|\bnations?\b"),
               ("adm1", r"\b(states?|provinces?|regions?|bundeslander|lander)\b"),
               ("adm2", r"\b(count(y|ies)|districts?|municipalit(y|ies)|communes?|parishes)\b")]
# dimension cue -> (cuboid, level of the bars)
DIM_CUES = [
    (r"\b(hispanic|latino|non[- ]?hispanic)\b", "ethnicity", "raceType"),
    (r"\b(race|races|racial|ethnic\w*)\b", "ethnicity", "race"),
    (r"\b(disease types?|disease categor\w*)\b", "comorbidity", "diseaseType"),
    (r"\b(comorbid\w*|underlying (conditions?|diseases?)|pre-?existing|diseases?|conditions?|causes?)\b",
     "comorbidity", "diseaseSubtype"),
    (r"\b(place of death|places of death|where (people|they)? ?died|death place|died at)\b", "placeofdeath", "deathPlaceType"),
    (r"\b(occupation\w*|jobs?|professions?|professionals?|workers?)\b", "occupation", "majorOccupation"),
    (r"\b(urbanicity|urban|rural|metro\w*|city size)\b", "urbanicity", "urbanicityType"),
    (r"\b(air quality|air pollution|pollut\w*|aqi|smog)\b", "airpollution", "pollution"),
    (r"\b(temperatures?|thermal|frosty|freezing|(hot|cold|warm|cool) (days?|weather))\b", "weather", "thermalSubtype"),
    (r"\bhumid\w*\b", "weather", "humidity"),
    (r"\bwind\w*\b", "weather", "windspeed"),
    (r"\b(rain\w*|precipitation)\b", "weather", "precipitation"),
    (r"\b(hesitan\w*|willing\w* to (get )?vaccinat\w*|vaccine (acceptance|attitude\w*))\b", "vaccinehesitancy", "hesitancyScore"),
]
BY_DIM = r"\b(by|per|across|for each|among|split by|broken down by|breakdown by|according to)\b"
GROUP_WORDS_RE = r"(countr(y|ies)|nations?|states?|provinces?|regions?|count(y|ies)|districts?|municipalit(y|ies)|continents?)\b"
NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                "twelve": 12, "fifteen": 15, "twenty": 20}


@dataclass
class Understanding:
    op: str
    slots: dict
    plans: list = field(default_factory=list)           # list[CubePlan]
    explicit: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    clarification: str | None = None
    followup: str | None = None
    nlu_source: str = "rules"


def _ent(e) -> dict:
    return {"level": e.level, "name": e.name, "iri": e.iri, "path": e.path}


def _cuboid_for_level(cat: Catalog, level: str) -> str | None:
    """The cuboid (with data) whose other dimensions reach `level` ('pollutant' -> airpollution)."""
    for key in cat.cuboids_with_data():
        C = cat.cuboid(key)
        if any(o == level or level in cat.ancestors(o) for o in C["other_levels"]):
            return key
    return None


def default_grain(start: str, end: str, time_level: str = "day") -> str:
    from datetime import date
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    if time_level != "day":
        return time_level
    return "day" if days <= 92 else "month"


MAX_WORD_MEMBERS = 40


def _hesitancy_ratio(q: str, cat: Catalog, members: list) -> dict | None:
    """Numerator / denominator answer lists for "strongest hesitancy [to vaccines available <range>]".
    The survey answers are hesitancyScore members, each under an availability range (its parent)."""
    strength = "strong" if re.search(r"\b(strong\w*|most hesitant)\b", q) else "any"
    prefixes = HESITANT_ANSWERS[strength]
    ranges = [m["name"] for m in members if m["level"] == "vaccineAvailabilityTimeRange"]
    scores = cat.members_of("hesitancyScore")
    by_iri = {m["iri"]: m for m in cat.members}

    def parent_name(m):
        p = by_iri.get(m.get("parent"))
        return p["name"] if p else None

    pool = [m for m in scores if not ranges or parent_name(m) in ranges]
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()                       # noqa: E731  ("Agree to  vaccinate")
    num = sorted({m["name"] for m in pool if any(norm(m["name"]).startswith(p.lower()) for p in prefixes)})
    den = sorted({m["name"] for m in pool if not any(norm(m["name"]).startswith(n.lower()) for n in NON_ANSWERS)})
    if not num or not den:
        return None
    return {"num": num, "den": den, "level": "hesitancyScore", "answers": prefixes,
            "range": ranges[0] if len(ranges) == 1 else None}


def _members_by_word(q: str, cat: Catalog, cuboid: str, cue_words: set,
                     countries: list[str] | None = None) -> tuple[str, list[str], str] | None:
    """A question word that appears as a whole word in several member names of this cuboid's dimensions.
    Returns (level, member names, word) at the level with the MOST matches (filters on two levels would
    intersect, so one level is chosen): "Engineers" matches one minor group ("Electrotechnology
    Engineers") but ten individual occupations, so the individual level covers the question best."""
    from backend.entities import STOPWORDS
    C = cat.cuboid(cuboid)
    levels = set(C["other_levels"]) | {a for o in C["other_levels"] for a in cat.ancestors(o)}
    cue_tokens = {t for w in cue_words for t in w.split()}
    for tok in dict.fromkeys(re.findall(r"[a-z]{4,}", q)):
        if tok in STOPWORDS or tok in cue_tokens:
            continue
        forms = {tok, tok[:-1]} if tok.endswith("s") else {tok, tok + "s"}
        stem = tok[:-1] if tok.endswith("s") else tok
        by_level: dict[str, list[str]] = {}
        for m in cat.members:
            words = fold(m["name"]).split()
            # "engineers" also names "Engineering Professionals ..." (the field as the HEAD of the name),
            # not "Civil Engineering Technicians" (technicians of a field)
            if m["level"] in levels and (forms & set(words) or (len(stem) >= 5 and words[:1] == [stem + "ing"])):
                by_level.setdefault(m["level"], []).append(m["name"])
        if countries:
            # only the levels these countries record (Slovakia: minor groups; Turkey: major groups)
            kept = {lv: v for lv, v in by_level.items() if any(cat.records(cuboid, lv, c) for c in countries)}
            by_level = kept or by_level
        if not by_level:
            continue
        level = max(by_level, key=lambda lv: (len(set(by_level[lv])), -len(cat.ancestors(lv))))
        names = sorted(set(by_level[level]))
        if len(names) <= MAX_WORD_MEMBERS:
            return level, names, tok
    return None


# cuboids whose dimensions DESCRIBE a region-day (its weather, air quality, urbanicity) rather than
# count a group of people: in "engineers on hot days" they are the condition, not the subject
CONTEXT_CUBOIDS = {"weather", "airpollution", "urbanicity"}
SUBJECT_SKIP = {"cases", "case", "deaths", "death", "confirmed", "died", "number", "total", "people", "days",
                "weather", "temperature", "count", "counts", "many", "much", "were", "with", "during"}


def level_words_plain(level: str) -> str:
    from backend.query_builder import level_words
    return level_words(level)


def _cue_members(q: str, cat: Catalog, cuboid: str, level: str, pos: int, word: str) -> tuple[str, list[str], str] | None:
    """The class named next to a cue of another cuboid: "at hot temperature" -> (thermalSubtype, ["Hot"]).
    Looks at up to three words before and two after the cue; longest phrase first; finest level first
    ("Hot" is both a thermal subtype and a type)."""
    levels = [level] + cat.ancestors(level)
    before = q[:pos].split()[-3:]
    after = q[pos + len(word):].split()[:2]
    names: dict[str, tuple[str, str]] = {}
    for lv in levels:
        for m in cat.members_of(lv):
            names.setdefault(fold(m["name"]), (lv, m["name"]))
    # the cue itself may hold the class ("hot days"); the window never joins words across the cue
    for words, side in ((before, "before"), (word.split(), "in"), (after, "after")):
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                phrase = " ".join(words[i:i + n])
                if phrase in names:
                    lv, name = names[phrase]
                    text = {"before": f"{phrase} {word}", "in": word, "after": f"{word} {phrase}"}[side]
                    return lv, [name], text
    return None


# ============================================================================ rules
def rule_slots(question: str, ex: Extraction, cat: Catalog) -> tuple[dict, set, list]:
    explicit = set(ex.explicit)
    notes = list(ex.notes)
    from backend.explain import is_explain_request
    if is_explain_request(question):
        return {"op": "explain"}, {"op"}, notes
    # Keyword rules read the question WITHOUT the matched names: "Logan County" must not mean
    # "group by county", nor "Most" (a place) mean "rank".
    q = " " + fold(question) + " "
    for e in ex.places + ex.members + [c for a in ex.ambiguous for c in a["candidates"][:1]]:
        q = q.replace(f" {e.matched} ", " ")
    q = re.sub(r"\s+", " ", q).strip()

    op = None
    for name, pat in RULES:
        if re.search(pat, q):
            op = name
            explicit.add("op")
            break
    places = [_ent(e) for e in ex.places]
    members = [_ent(e) for e in ex.members]
    if op != "compare" and len(places) > 1:
        # "Feni, Chittagong, Bangladesh": the state and country only locate Feni; filtering on them too is
        # redundant and makes the answer read "in Feni; Chittagong; Bangladesh"
        inner = [p for p in places if not any(p["name"] in o.get("path", [])[1:] for o in places if o is not p)]
        if inner:
            places = inner

    # the dimensions asked about, in question order: "by race", "occupation ... at hot temperature"
    cues = sorted(((mt.start(), mt.group(0), cub, lvl) for pat, cub, lvl in DIM_CUES for mt in re.finditer(pat, q)),
                  key=lambda c: c[0])
    member_cuboid = next((c for c in (_cuboid_for_level(cat, m["level"]) for m in members) if c), None)
    first = next((c for c in cues if c[2] == member_cuboid), cues[0] if cues else None)
    dim_cuboid, dim_level = (first[2], first[3]) if first else (None, None)
    cuboid = member_cuboid or dim_cuboid or "spatiotemporal"
    # "engineers ... on Very Warm days": the SUBJECT is occupation; the weather class only describes the
    # region-days. A subject cuboid named by a cue wins over a context cuboid named by a member.
    subject = next((c[2] for c in cues if c[2] not in CONTEXT_CUBOIDS), None)
    if cuboid in CONTEXT_CUBOIDS and not subject:
        # "cases among engineers in Slovakia at hot temperature": no occupation cue word, but "engineers"
        # names occupations; when the words name members of exactly ONE subject cuboid, it is the subject
        skip = {c[1] for c in cues} | SUBJECT_SKIP
        hits = [c for c in cat.cuboids_with_data() if c not in CONTEXT_CUBOIDS | {"spatiotemporal"}
                and _members_by_word(q, cat, c, skip)]
        if len(hits) == 1:
            subject = hits[0]
    if subject and subject != cuboid and (member_cuboid in CONTEXT_CUBOIDS or cuboid in CONTEXT_CUBOIDS):
        cuboid = subject
    # "cases among registered nurses in the US": words that name members of a subject data set while
    # nothing else points there. Never answer such a question from the unfiltered case data.
    subject_words = None
    if cuboid == "spatiotemporal" and not members and not cues:
        for c in cat.cuboids_with_data():
            if c in CONTEXT_CUBOIDS | {"spatiotemporal"}:
                continue
            found = _members_by_word(q, cat, c, SUBJECT_SKIP)
            if found:
                subject_words = (c, found)
                break
    if member_cuboid or dim_cuboid:
        explicit.add("cuboid")
    # A condition from ANOTHER cuboid is matched by the same region and day where both cuboids allow it
    # (drill-across: "across"); otherwise it is reported in the answer, never dropped silently.
    from backend.query_builder import across_problem
    unmet, across = [], []

    def add_across(cub: str, level: str, names: list[str], text: str) -> None:
        problem = across_problem(cat, cuboid, cub, level)
        if problem:
            unmet.append({"text": text, "cuboid": cub, "reason": problem})
            return
        for a in across:
            if a["cuboid"] == cub and a["level"] == level:
                a["values"] = sorted(set(a["values"]) | set(names))
                return
        across.append({"cuboid": cub, "level": level, "values": names, "text": text})

    if subject_words:
        c, (lv, names, word) = subject_words
        unmet.append({"text": word, "cuboid": c, "reason": f"the question was read as being about the case data, "
                      f"where \"{word}\" cannot be applied; ask about {level_words_plain(lv)}s explicitly "
                      f"(e.g. \"deaths among {names[0]}\")"})
    for m in list(members):
        mc = _cuboid_for_level(cat, m["level"])
        if mc and mc != cuboid:
            add_across(mc, m["level"], [m["name"]], m["name"])
            members.remove(m)
    for pos, word, cub, lvl in cues:
        if cub == cuboid:
            # "cases in Bavaria on hot days": the class next to the cue filters this cuboid ("hot" alone is
            # too common a word for the name matcher); a cue of the subject itself is never a condition
            found = None if members else _cue_members(q, cat, cub, lvl, pos, word)
            if found:
                members.append({"level": found[0], "name": found[1][0], "iri": None, "path": [found[1][0]]})
                explicit.add("members")
            continue
        if any(a["cuboid"] == cub for a in across) or any(u["text"] == word for u in unmet):
            continue
        found = _cue_members(q, cat, cub, lvl, pos, word)
        if found:
            add_across(cub, found[0], found[1], found[2])
        elif not across_problem(cat, cuboid, cub, lvl) and re.search(
                rf"\b(by|per|across|each|split by|broken down by|according to)\s+(the\s+)?(daily\s+)?{re.escape(word)}", q):
            # "engineers in Slovakia by temperature": one group per class of the other cuboid
            across.append({"cuboid": cub, "level": lvl, "values": [], "group": True, "text": word})
        else:
            unmet.append({"text": word, "cuboid": cub,
                          "reason": across_problem(cat, cuboid, cub, lvl) or "no class was named (e.g. "
                          + ", ".join(f'"{n.strip()}"' for n in [m["name"] for m in cat.members_of(lvl)][:3]) + ")"})
    # Words that name a GROUP of members ("Engineers" -> every occupation called "... Engineers";
    # "hazardous" -> every "Hazardous ..." air-quality band), when no member was matched exactly.
    if cuboid != "spatiotemporal" and not members:
        asked = sorted({x for p in places for x in ([p["name"]] if p["level"] == "country" else p.get("path", [])[1:])
                        if any(m["name"] == x for m in cat.members_of("country"))})
        if not asked and ex.measure:
            # no country named: the countries that hold the measure asked ("cases among engineers": Slovakia
            # and Turkey; US occupation rows hold deaths only)
            asked = sorted(cat.cuboid(cuboid).get("coverage", {}).get(ex.measure, {}))
        found = _members_by_word(q, cat, cuboid, {c[1] for c in cues}, asked or None)
        if found:
            level, picked, word = found
            members = [{"level": level, "name": n, "iri": None, "path": [n]} for n in picked]
            explicit.add("members")
            from backend.answer import level_label           # (lazy: answer imports this module)
            from backend.query_builder import display_name
            lab = level_label(level)
            notes.append(f'"{word}" read as {len(picked)} {lab}' + ("s" if len(picked) > 1 and not lab.endswith("s") else "")
                         + ": " + ", ".join(display_name(n) for n in picked[:12]) + (" ..." if len(picked) > 12 else ""))
    # "PM2.5 bands", "major occupations by group": a member whose CHILD level is a dimension of the
    # cuboid -> break down by that child level, filtered to the member
    if members and not dim_level and re.search(r"\b(bands?|levels?|categor\w*|groups?|types?|subtypes?|kinds?|split|breakdown)\b", q):
        for m in members:
            kids = [k for k in cat.level(m["level"]).get("children", []) if cuboid and
                    any(o == k or k in cat.ancestors(o) for o in cat.cuboid(cuboid)["other_levels"])]
            if kids:
                dim_cuboid, dim_level = cuboid, kids[0]
                break

    group_by = None
    for level, pat in GROUP_WORDS:
        if re.search(pat, q):
            group_by = level
            explicit.add("group_by")
            break
    geo_group_stated = group_by in GEO_LEVELS and "group_by" in explicit
    if (dim_level and (re.search(BY_DIM, q) or op in ("share", None, "rank") or members) and cuboid == dim_cuboid
            and op != "total" and not geo_group_stated):
        if not (members and op in ("trend",)):
            op = "breakdown" if op in (None, "rank", "profile") else op
            group_by = dim_level
            explicit |= {"op", "group_by"}

    grp_across = next((a for a in across if a.get("group")), None)
    if grp_across and not geo_group_stated and op != "trend":
        op = "breakdown" if op in (None, "rank", "profile", "total") else op
        group_by = grp_across["level"]
        explicit |= {"op", "group_by"}

    if op is None and group_by and re.search(rf"\b(per|by|each|every|across|all)\s+(the\s+)?\w*\s*{GROUP_WORDS_RE}", q):
        op = "rank"                                  # "cases per county in Bavaria" is a ranking
        explicit.add("op")
    if op is None:                                   # no cue words: decide from what was named
        if len(places) >= 2:
            op = "compare"
        elif len(places) == 1 and not ex.measure and not ex.start:
            op = "profile"
        elif places:
            op = "trend"
        else:
            op = "rank"
    if op == "compare" and len(places) < 2 and not group_by:
        op = "trend" if places else "rank"
    if op == "compare" and re.search(RULES[3][1], q):     # "compare X and Y over time" -> one line each
        op = "trend"
    if op == "profile" and not places:
        op = "rank"
    highlight = []
    if op == "share" and members and group_by is None:
        # "What share of US deaths happened in nursing homes?": the share OF that member among its
        # siblings, not that member's deaths split by state
        group_by, op = members[0]["level"], "breakdown"
        highlight = [x["name"] for x in members]
        members = []
        explicit |= {"op", "group_by"}

    # two or more members of ONE level and no places: "Urban or rural?" compares those members
    members = list({m["name"]: m for m in members}.values())
    levels_named = {m["level"] for m in members}
    if (len(members) >= 2 and len(levels_named) == 1 and len(places) < 2 and op in (None, "rank", "breakdown", "compare")
            and not grp_across):                     # "engineers by temperature": the split asked wins
        op, group_by = "compare", members[0]["level"]
        explicit |= {"op", "group_by"}
    # "Which countries have the strongest vaccine hesitancy ...": a SHARE of respondents per country
    ratio = None
    if cuboid == "vaccinehesitancy" and op in ("rank", "compare") and group_by in GEO_LEVELS:
        ratio = _hesitancy_ratio(q, cat, members)
        if ratio:
            members = [m for m in members if m["level"] != "vaccineAvailabilityTimeRange"]
            notes.append("hesitancy = share of survey respondents answering " + " or ".join(
                f'"{a}"' for a in ratio["answers"]) + (f' for vaccines {ratio["range"].lower()}' if ratio.get("range") else "")
                + '; "did not respond" is not counted as an answer')

    qn = re.sub(rf"\b({'|'.join(NUMBER_WORDS)})\b", lambda w: str(NUMBER_WORDS[w[1]]), q)   # "three" -> 3
    m = re.search(r"\b(?:top|bottom|first|lowest|highest|best|worst)\s+(\d{1,3})\b|\b(\d{1,3})\s+(?:\w+[- ]?\w*\s+)?"
                  r"(?:countr|state|count|district|region|province|place)", qn)
    top_n = int(m[1] or m[2]) if m else None
    if not top_n and re.search(ONE_WINNER, q):
        top_n = 1                                    # "the district with max cases": one winner
    if top_n:
        explicit.add("top_n")
    measures = ["Confirmed", "Deaths"] if re.search(BOTH_MEASURES, question.lower()) else None
    if measures:
        explicit.add("measure")
    order = "asc" if re.search(r"\b(lowest|least|fewest|smallest|best|bottom|minimum)\b", q) else "desc"
    if re.search(r"\b(lowest|least|fewest|smallest|best|bottom|minimum|highest|top|most|largest|worst|maximum)\b", q):
        explicit.add("order")
    grain = None
    if re.search(r"\b(daily|per day|by day|each day|day by day)\b", q):
        grain = "day"
    elif re.search(r"\b(weekly|per week|by week|each week)\b", q):
        grain = "day"
        notes.append("CovKG has no week level: shown by day")
    elif re.search(r"\b(monthly|per month|by month|each month)\b", q):
        grain = "month"
    elif re.search(r"\b(yearly|annual\w*|per year|by year|each year)\b", q):
        grain = "year"
    if grain:
        explicit.add("grain")

    slots = {"op": op, "cuboid": cuboid, "measure": ex.measure, "group_by": group_by, "series_by": None,
             "places": places, "members": members, "start": ex.start, "end": ex.end, "grain": grain,
             "order": order, "top_n": top_n, "highlight": highlight, "unmet": unmet, "measures": measures,
             "across": across,
             "ratio": ratio, "want_population": bool(re.search(r"\bpopulat", question.lower())),
             "ambiguous": [{"text": a["text"],
                                                             "candidates": [_ent(c) for c in a["candidates"]]}
                                                            for a in ex.ambiguous]}
    return slots, explicit, notes


# ============================================================================ slots -> plans
def finalize(slots: dict, cat: Catalog, notes: list) -> tuple[list[CubePlan], str | None]:
    """Defaults, then CubePlan(s). Returns (plans, clarification). A question about cases AND deaths
    gets the same plans once per measure (each measure that holds data in the cuboid)."""
    import dataclasses
    ms = slots.get("measures")
    if ms and slots.get("op") not in ("explain", "help") and slots.get("cuboid"):
        fill = cat.cuboid(slots["cuboid"]).get("measure_fill", {})
        have = [m for m in ms if fill.get(m, {}).get("filled")]
        for m in ms:
            if m not in have:
                notes.append(f"the {slots['cuboid']} data holds no {'deaths' if m == 'Deaths' else 'case counts'}")
        slots["measure"] = have[0] if have else ms[0]
        ms = have
    plans, clar = _finalize_one(slots, cat, notes)
    for p in plans:                                  # conditions from another cuboid apply to every plan
        p.across = [{k: a[k] for k in ("cuboid", "level", "values", "group") if k in a} for a in slots.get("across") or []]
    if clar or not plans or not ms or len(ms) < 2:
        return plans, clar
    return plans + [dataclasses.replace(p, measure=m) for m in ms[1:] for p in plans], None


def _finalize_one(slots: dict, cat: Catalog, notes: list) -> tuple[list[CubePlan], str | None]:
    s = slots
    if s.get("ambiguous"):
        a = s["ambiguous"][0]
        opts = [f"{c['name']} ({', '.join(c['path'][1:3])})" for c in a["candidates"][:8]]
        return [], (f"\"{a['text'].title()}\" matches {len(a['candidates'])} places: " + "; ".join(opts)
                    + ". Which one do you mean? Add its state or country, e.g. \"Logan County, Ohio\".")
    if s["op"] in ("explain", "help"):
        return [], None
    C = cat.cuboid(s["cuboid"])
    if not s.get("measure"):
        fill = C.get("measure_fill", {})
        s["measure"] = "Confirmed" if fill.get("Confirmed", {}).get("filled") else "Deaths"
        if s["measure"] == "Deaths" and s["cuboid"] != "spatiotemporal":
            notes.append(f"the {s['cuboid']} data holds deaths only")
    s["start"] = s.get("start") or FIRST.isoformat()
    s["end"] = s.get("end") or LAST.isoformat()

    places = s["places"]
    filters: dict[str, list[str]] = {}
    for m in s["members"]:
        filters.setdefault(m["level"], []).append(m["name"])
    if (s.get("group_by") == "pollution" and "pollutant" not in filters and "pollution" not in filters
            and cat.cuboid(s["cuboid"]).get("value_layout", {}).get("layout") == "replicated"):
        # each region-day carries one band PER POLLUTANT: shares need one pollutant (PM2.5 if present)
        pols = [m["name"] for m in cat.members_of("pollutant")]
        pick = next((p for p in pols if "2.5" in p), pols[0] if pols else None)
        if pick:
            filters["pollutant"] = [pick]
            notes.append(f"each day carries one air-quality band per pollutant: {pick} is shown "
                         "(name another pollutant to change it)")

    def place_filter(fs: dict, p: dict) -> None:
        # adm2 names repeat across states (ten "Logan County"): filter adm2 by IRI, others by name
        fs.setdefault(p["level"], []).append(p["iri"] if p["level"] == "adm2" else p["name"])

    op = s["op"]
    plans = []
    if s.get("ratio"):
        # numerator and denominator answer counts, divided in the answer (shares of survey respondents):
        # per place for rankings, totals and profiles; per time step for trends
        r = s["ratio"]
        out = []
        for names in (r["num"], r["den"]):
            fs = copy.deepcopy(filters)
            fs[r["level"]] = names
            for p in places:
                place_filter(fs, p)
            if op == "trend":
                out.append(CubePlan(op="trend", cuboid=s["cuboid"], measure=s["measure"],
                                    series_by=places[0]["level"] if len(places) > 1 else None, filters=fs,
                                    time=TimeSpec(s["start"], s["end"], s.get("grain")
                                                  or default_grain(s["start"], s["end"], C["time_level"]))))
            else:
                g = s.get("group_by")
                level = g if g in GEO_LEVELS else (places[0]["level"] if places else "country")
                out.append(CubePlan(op="rank", cuboid=s["cuboid"], measure=s["measure"], group_by=level, filters=fs,
                                    time=TimeSpec(s["start"], s["end"])))
        return out, None
    if op in ("trend", "profile"):
        series = s.get("series_by")
        levels = {p["level"] for p in places}
        if len(places) >= 2 and len(levels) == 1 and not series:
            series = places[0]["level"]
        fs = copy.deepcopy(filters)
        if len(levels) > 1:                       # "Bavaria and Italy over time": one plan per place
            for p in places:
                f2 = copy.deepcopy(filters)
                place_filter(f2, p)
                plans.append(CubePlan(op="trend", cuboid=s["cuboid"], measure=s["measure"], series_by=p["level"],
                                      filters=f2, time=TimeSpec(s["start"], s["end"], s.get("grain")
                                                                or default_grain(s["start"], s["end"], C["time_level"]))))
            return plans, None
        for p in places:
            place_filter(fs, p)
        if s.get("group_by") and not series:      # "trend by country" -> one line per country
            series = s["group_by"]
        plans.append(CubePlan(op="trend", cuboid=s["cuboid"], measure=s["measure"], series_by=series, filters=fs,
                              time=TimeSpec(s["start"], s["end"],
                                            s.get("grain") or default_grain(s["start"], s["end"], C["time_level"]))))
        return plans, None

    group_by = s.get("group_by")
    if op == "total":
        # one number: summed over the places named (or over every country with data), filters kept
        level = places[0]["level"] if places else (group_by if group_by in GEO_LEVELS else "country")
        fs = copy.deepcopy(filters)
        for p in places:
            place_filter(fs, p)
        return [CubePlan(op="rank", cuboid=s["cuboid"], measure=s["measure"], group_by=level, filters=fs,
                         time=TimeSpec(s["start"], s["end"]))], None
    if op == "compare":
        levels = {p["level"] for p in places}
        if len(levels) > 1:                       # places at different levels: one plan per place
            for p in places:
                f2 = copy.deepcopy(filters)
                place_filter(f2, p)
                plans.append(CubePlan(op="rank", cuboid=s["cuboid"], measure=s["measure"], group_by=p["level"],
                                      filters=f2, time=TimeSpec(s["start"], s["end"])))
            return plans, None
        # a split by categories ("urban vs rural in the US") is kept; otherwise the places are compared
        group_by = group_by if (group_by in levels or not places or (group_by and group_by not in GEO_LEVELS)) \
            else places[0]["level"]
    if not group_by:                              # rank/share: one level below the place named
        if len(places) == 1 and places[0]["level"] in ("continent", "country", "adm1"):
            group_by = {"continent": "country", "country": "adm1", "adm1": "adm2"}[places[0]["level"]]
            avail = C["geo_levels"] + [a for g in C["geo_levels"] for a in cat.ancestors(g)]
            if group_by not in avail:
                group_by = places[0]["level"]
        elif places:
            group_by = places[0]["level"]
        else:
            group_by = "country"
    fs = copy.deepcopy(filters)
    for p in places:
        place_filter(fs, p)
    top_n = s.get("top_n") or (10 if op == "rank" else None)
    plans.append(CubePlan(op="compare" if op == "compare" and len(fs.get(group_by, [])) >= 2 else
                          ("rank" if op in ("compare", "profile") else op),
                          cuboid=s["cuboid"], measure=s["measure"], group_by=group_by, filters=fs,
                          time=TimeSpec(s["start"], s["end"]), order=s.get("order") or "desc", top_n=top_n))
    return plans, None


# ============================================================================ LLM layer
SYSTEM_PROMPT = """You convert questions about the CovKG COVID-19 knowledge graph into a JSON query plan.
Reply with ONE JSON object and nothing else. Omit any key you are unsure of.

Data: {first} to {last}. It is a data cube split into separate cuboids (never combine two):
{cuboids}

Operations (key "op"):
  rank       top/bottom places or members by a measure (needs group_by)
  trend      a measure over time (grain: day, month or year); optional series_by for one line per member
  compare    two or more places side by side
  share      each place's part of the total (needs group_by)
  breakdown  a measure split by a non-geographic dimension (group_by = that dimension's level)
  profile    an overview of one place

Geography levels, coarse to fine: continent, country, adm1 (state/province/region), adm2 (county/district).
Measures: Confirmed (cases), Deaths.

JSON keys: op, cuboid, measure, group_by, series_by, places (list of place names exactly as the user
wrote them), start, end (YYYY-MM-DD), grain, order ("desc" or "asc"), top_n (integer 1-50).
If a "Previous plan" is given and the question continues it, return ONLY the keys the new question changes."""


def llm_system(cat: Catalog) -> str:
    lines = []
    for k in cat.cuboids_with_data():
        C = cat.cuboid(k)
        measures = [m for m in C["measures"] if C["measure_fill"][m]["filled"]]
        cs = C.get("countries_with_data", [])
        where = ", ".join(cs) if len(cs) <= 8 else f"{len(cs)} countries"
        lines.append(f"  {k}: measures {'/'.join(measures)}; geography {'/'.join(C['geo_levels'])}; "
                     f"time {C['time_level']}; other levels: {', '.join(C['other_levels']) or 'none'}; data for {where}")
    return SYSTEM_PROMPT.format(first=FIRST, last=LAST, cuboids="\n".join(lines))


def merge_llm(slots: dict, explicit: set, js: dict, cat: Catalog, linker: EntityLinker,
              question: str = "") -> tuple[dict, set]:
    """Overlay VALIDATED LLM values on slots the rules did not state. Returns (slots, slots_changed).

    Guard rails, each added after the LLM (Groq) did exactly this on the mirror:
      * a cuboid switch only together with a dimension of that cuboid ("India's infections month by
        month" was moved to the air-pollution cuboid);
      * top_n only when the question holds a number ("where was it worst" became top 1);
      * a window entirely outside the data is ignored ("last year" became 2025);
      * a year is not a number for top_n ("worst in Europe during 2021" became top 1);
      * the measure stays with the rules ("worst-hit" became Deaths);
      * geographic grouping stays with the rules ("worst in Europe" was grouped by state);
      * in a conversation, LLM-filled slots do not override remembered ones (see understand)."""
    s = copy.deepcopy(slots)
    changed = set()
    levels = set(cat.data["levels"])

    def take(key, ok):
        if key in js and key not in explicit and ok(js[key]) and js[key] != s.get(key):
            s[key] = js[key]
            changed.add(key)

    take("op", lambda v: v in OPS and v not in ("explain", "help"))
    dims = {js.get("group_by"), js.get("series_by")} - {None}
    take("cuboid", lambda v: v in cat.cuboids_with_data() and (v == "spatiotemporal" or any(
        o == d or d in cat.ancestors(o) for d in dims for o in cat.cuboid(v)["other_levels"] if d in levels)))
    # the measure is left to the rules: they read "deaths", "died", "cases" reliably, while the LLM turned
    # "worst-hit" into Deaths (Germany has none, so the answer was empty)
    # geographic levels come from the rules' level words ("countries", "states"); the LLM chose "adm1"
    # for "where was it worst in Europe", so it may only pick NON-geographic dimensions here
    take("group_by", lambda v: v in levels and v not in GEO_LEVELS)
    take("series_by", lambda v: v in levels and v not in GEO_LEVELS)
    take("grain", lambda v: v in ("day", "month", "year"))
    take("order", lambda v: v in ("asc", "desc"))
    no_dates = re.sub(r"\b(19|20)\d\d\b|\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{2,4}", " ", question.lower())
    has_number = bool(re.search(r"\b\d{1,3}\b|\b(" + "|".join(NUMBER_WORDS) + r")\b", no_dates))   # a year is no top-N
    take("top_n", lambda v: isinstance(v, int) and 1 <= v <= 50 and has_number)
    if "time" not in explicit:
        st, en = js.get("start"), js.get("end")
        if (all(isinstance(x, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", x) for x in (st, en)) and st <= en
                and st <= LAST.isoformat() and en >= FIRST.isoformat()):
            s["start"], s["end"] = max(st, FIRST.isoformat()), min(en, LAST.isoformat())
            changed.add("time")
    if isinstance(js.get("places"), list) and "places" not in explicit and js["places"]:
        ex = linker.extract(" , ".join(str(x) for x in js["places"][:10]))
        if ex.places:
            s["places"] = [_ent(e) for e in ex.places]
            changed.add("places")
    return s, changed


def _previous_summary(last) -> str:
    p = last.slots
    summary = {k: p.get(k) for k in ("op", "cuboid", "measure", "group_by", "series_by", "start", "end", "grain", "top_n")}
    summary["places"] = [x["name"] for x in p.get("places", [])][:8]
    return f"\nPrevious question: {last.question}\nPrevious plan: {json.dumps(summary, ensure_ascii=False)}"


def _fit_cuboid(u: Understanding, cat: Catalog) -> None:
    """An inherited cuboid must cover the places now asked about: "Logan County, Ohio" after a question
    on South African air quality goes back to the case data, it does not fail on air pollution."""
    s = u.slots
    places = s.get("places", [])
    if not places or s.get("cuboid") == "spatiotemporal":
        return
    have = set(cat.countries_with_data(s["cuboid"]))
    countries = {p["name"] if p["level"] == "country" else (p.get("path") or [None, None, None])[
        {"adm1": 1, "adm2": 2}.get(p["level"], 1)] for p in places if p["level"] != "continent"}
    if countries and not countries & have:
        u.notes.append(f"the {s['cuboid']} data has no {', '.join(sorted(c for c in countries if c))}: "
                       f"answered from the case data (spatiotemporal) instead")
        s["cuboid"], s["members"], s["measure"] = "spatiotemporal", [], s.get("measure") if "measure" in u.explicit else None
        if s.get("group_by") not in GEO_LEVELS:
            s["group_by"] = None
        if s["op"] == "breakdown":
            s["op"] = "profile" if len(places) == 1 else "compare"
        u.op = s["op"]


# ============================================================================ entry point
def _llm_understand(question: str, linker: EntityLinker, cat: Catalog, last, notes: list) -> Understanding | None:
    """Phase D: the LLM's structured plan, resolved and validated (backend/parser.py). None = use the rules."""
    from backend import parser
    js = parser.parse(question, cat, last)
    if js is None:
        return None
    slots, pnotes, refusal = parser.resolve(js, question, cat, linker, last)
    op = slots.get("op") or js["intent"]
    u = Understanding(op, slots, explicit=sorted(k for k in slots if k != "llm_plan"), notes=notes + pnotes,
                      nlu_source="llm")
    if js["followup_mode"] == "refine" and last is not None:
        u.followup = "refine"
    if refusal:
        u.clarification = refusal["text"]
        slots["refusal_facts"] = refusal["facts"]
        return u
    if op in ("help", "explain", "catalog"):
        return u
    if op in ("align", "correlate"):
        u.plans = parser.align_plans(slots, cat)
        return u
    u.plans, u.clarification = finalize(u.slots, cat, u.notes)
    return u


def _unmet_refusal(u: Understanding, cat: Catalog) -> None:
    """A condition that cannot be applied stops the question (it is never answered without it)."""
    if u.clarification or not u.slots.get("unmet"):
        return
    words = {"spatiotemporal": "case and death"}
    lead = "; ".join(f"\"{x['text']}\" is recorded in CovKG's {words.get(x['cuboid'], x['cuboid'])} data, but "
                     + (x.get("reason") or "it cannot be combined with this question") for x in u.slots["unmet"])
    u.clarification = (f"I cannot answer that as asked: {lead}. I will not answer without that condition, because "
                       f"the result would not be what you asked.")


def understand(question: str, linker: EntityLinker, cat: Catalog, last=None) -> Understanding:
    from backend.followup import is_followup, resolve
    ex = linker.extract(question)
    slots, explicit, notes = rule_slots(question, ex, cat)
    if slots["op"] == "explain":
        return Understanding("explain", slots, explicit=sorted(explicit))
    llm = get_llm()
    if llm.enabled and slots["op"] != "help":
        u = _llm_understand(question, linker, cat, last, list(ex.notes))
        if u is not None:
            return u
    source = "rules"
    u = Understanding(slots["op"], slots, explicit=sorted(explicit), notes=notes, nlu_source=source)
    if u.op != "help" and is_followup(question, u, last):
        u.slots, u.followup = resolve(u, last, question)
        u.op = u.slots["op"]
        _fit_cuboid(u, cat)
    if u.op == "help":
        return u
    u.plans, u.clarification = finalize(u.slots, cat, u.notes)
    _unmet_refusal(u, cat)
    return u
