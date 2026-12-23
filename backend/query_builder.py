"""
CubePlan -> SPARQL (templates only; the LLM never writes SPARQL) -> pandas.

    plan = CubePlan(op="rank", cuboid="spatiotemporal", measure="Confirmed", group_by="country", top_n=10)
    result = execute(plan, get_store(), get_catalog())      # result.df, result.caveats, result.parts

THE ONE IDEA TO REMEMBER: in CovKG a measure is a RUNNING TOTAL for some (cuboid, country) pairs and a
PER-PERIOD count for others (the catalog computed which). So every value this module returns means
"NEW <measure> IN THE TIME WINDOW", and it is computed differently per group of countries:

    per_period:  SUM(v) over the time members in the window
    cumulative:  per series (region x other dimensions): the value on the LAST time member with data
                 up to `to`, minus the value on the last one before `from`; then SUM over series.
                 Not MAX: the US county series are garbled early on (Los Angeles shows 193,576 cases
                 on 2020-01-22 and its maximum on 2020-04-08), so a maximum can lie in the wrong place.

The countries are split into those groups, ONE query per group is sent (each restricted to its
countries with VALUES), and the answers are combined in pandas.

Other rules baked in (see docs/data_findings.md):
  * every query runs inside the cuboid's own named graph (members repeat per graph);
  * an observation sits at Admin2 OR Admin1 grain: geography is a UNION of one branch per grain;
  * measures are strings, maybe "": FILTER(?raw != "") before xsd:decimal();
  * member IRIs hold two '#': members are matched by name literals (or STR(?x) for IRIs).
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import date

import pandas as pd

from .catalog import Catalog
from .schema_sync import time_key

OPS = ("rank", "trend", "compare", "share", "breakdown")
AGGS = ("sum",)
GRAINS = ("day", "month", "year")
GEO = ("adm2", "adm1", "country", "continent")
LEVEL_NAMES = {"adm2": "county / district", "adm1": "state / region", "country": "country", "continent": "continent"}
DATA_START, DATA_END = "2020-01-01", "2022-12-31"   # the mirror's day members
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


QUALITY_GRAPH = "https://bike-csecu.com/datasets/CovKG/graph/quality"      # written by mirror/audit.py
QUALITY_NS = "https://bike-csecu.com/datasets/CovKG/quality#"


class PlanError(ValueError):
    """The plan cannot be answered from this cube (message is shown to the user)."""


class AcrossError(PlanError):
    """A condition from another cuboid cannot be matched for any country asked (the answer may drop it)."""


@dataclass
class TimeSpec:
    start: str | None = None      # ISO day, inclusive
    end: str | None = None        # ISO day, inclusive
    grain: str | None = None      # trend bucket: day | month | year


@dataclass
class CubePlan:
    op: str
    cuboid: str = "spatiotemporal"
    measure: str = "Confirmed"
    agg: str = "sum"
    group_by: str | None = None              # rank/compare/share/breakdown: the level of the bars
    series_by: str | None = None             # trend: one line per member of this level
    filters: dict[str, list[str]] = field(default_factory=dict)   # level -> member names (or IRIs)
    time: TimeSpec = field(default_factory=TimeSpec)
    order: str = "desc"
    top_n: int | None = None
    # conditions from ANOTHER cuboid, matched by the same region and day (drill-across):
    # [{"cuboid": "weather", "level": "thermalSubtype", "values": ["Hot"]}]
    across: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CubePlan":
        d = dict(d)
        d["time"] = TimeSpec(**(d.get("time") or {}))
        return cls(**d)


@dataclass
class Part:
    semantics: str                # per_period | cumulative | cumulative_daily
    countries: list[str]
    sparql: str
    sparql_attr: str | None = None   # cumulative_daily: the attribute query (B) next to the values (A)


@dataclass
class PlanResult:
    plan: CubePlan
    df: pd.DataFrame
    parts: list[Part]
    caveats: list[str]
    semantics: dict[str, str]     # country -> semantics used
    seconds: float = 0.0
    cached: bool = False
    source: str = ""
    total: float | None = None    # share / breakdown: the sum over ALL groups, the denominator of the shares


# =========================================================================== validation

def _dimension_of(cat: Catalog, level: str) -> str | None:
    return cat.level(level).get("dimension")


def _reach(cat: Catalog, start: str, target: str) -> bool:
    return start == target or target in cat.ancestors(start)


def _norm_day(s: str | None, end: bool = False) -> str | None:
    """Accept 2021, 2021-03 or 2021-03-15; return an ISO day (first or last day of the period)."""
    if not s:
        return None
    s = str(s).strip()
    if re.fullmatch(r"\d{4}", s):
        return f"{s}-12-31" if end else f"{s}-01-01"
    m = re.fullmatch(r"(\d{4})-(\d{1,2})", s)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        if not end:
            return f"{y}-{mo:02d}-01"
        nxt = date(y + (mo == 12), mo % 12 + 1, 1)
        return (nxt.fromordinal(nxt.toordinal() - 1)).isoformat()
    try:
        return date.fromisoformat(s).isoformat()
    except ValueError:
        raise PlanError(f"not a date: {s!r} (use YYYY, YYYY-MM or YYYY-MM-DD)") from None


def validate(plan: CubePlan, cat: Catalog) -> CubePlan:
    """Check every slot against the catalog; normalise dates. Raises PlanError with a readable reason."""
    if plan.op not in OPS:
        raise PlanError(f"unknown operation {plan.op!r}; known: {', '.join(OPS)}")
    try:
        C = cat.cuboid(plan.cuboid)
    except KeyError as e:
        raise PlanError(str(e).strip('"')) from None
    if not C["has_data"]:
        raise PlanError(f"the {plan.cuboid} cuboid is declared in CovKG but holds no data")
    if plan.measure not in C["measures"]:
        raise PlanError(f"{plan.cuboid} has no measure {plan.measure!r} (it has {', '.join(C['measures'])})")
    if not C["measure_fill"][plan.measure]["filled"]:
        raise PlanError(f"{plan.measure} is empty in the {plan.cuboid} cuboid")
    if plan.agg not in AGGS:
        raise PlanError(f"aggregate {plan.agg!r} is not supported yet (only: {', '.join(AGGS)})")
    if plan.order not in ("desc", "asc"):
        raise PlanError("order must be 'desc' or 'asc'")
    if plan.top_n is not None and not (1 <= int(plan.top_n) <= 100):
        raise PlanError("top_n must be between 1 and 100")

    def reachable(level: str, role: str) -> None:
        try:
            dim = _dimension_of(cat, level)
        except KeyError:
            raise PlanError(f"unknown level {level!r}") from None
        if level in GEO:
            if not any(_reach(cat, g, level) for g in C["geo_levels"]):
                raise PlanError(f"{plan.cuboid} cannot be split by {level} (its finest geography is "
                                f"{' / '.join(C['geo_levels'])})")
        elif dim == "time":
            if not C["time_level"] or not _reach(cat, C["time_level"], level):
                raise PlanError(f"{plan.cuboid} has no {level} resolution (its time level is {C['time_level']})")
        elif not any(_reach(cat, o, level) for o in C["other_levels"]):
            raise PlanError(f"{level} is not a dimension of the {plan.cuboid} cuboid "
                            f"(it has: {', '.join(C['geo_levels'] + C['other_levels'])})")
        if role == "group" and dim == "time":
            raise PlanError("to split by time use op='trend' with time.grain")

    across_group = {a["level"] for a in plan.across if a.get("group")}
    if plan.op in ("rank", "compare", "share", "breakdown"):
        if not plan.group_by:
            raise PlanError(f"op {plan.op!r} needs group_by")
        if plan.group_by not in across_group:             # else: a level of the OTHER cuboid (checked below)
            reachable(plan.group_by, "group")
        if plan.op == "breakdown" and plan.group_by in GEO:
            raise PlanError("breakdown is by a non-geographic dimension; use rank for places")
        if plan.op == "compare" and len(plan.filters.get(plan.group_by, [])) < 2:
            raise PlanError(f"compare needs two or more {plan.group_by} members in filters")
    if plan.op == "trend":
        g = plan.time.grain or C["time_level"]
        if g not in GRAINS:
            raise PlanError(f"time grain must be one of {GRAINS}")
        reachable(g, "time")
        plan.time.grain = g
        if plan.series_by:
            reachable(plan.series_by, "series")
            if _dimension_of(cat, plan.series_by) == "time":
                raise PlanError("series_by cannot be a time level")
    for lvl, vals in plan.filters.items():
        reachable(lvl, "filter")
        if not vals:
            raise PlanError(f"empty filter for {lvl}")
        if _dimension_of(cat, lvl) == "time":
            raise PlanError("filter time with time.start / time.end")

    for a in plan.across:
        problem = across_problem(cat, plan.cuboid, a.get("cuboid", ""), a.get("level", ""))
        if problem:
            raise PlanError(problem)
        if not a.get("values") and not a.get("group"):
            raise PlanError(f"empty condition on {a['level']}")

    plan.time.start = _norm_day(plan.time.start) or DATA_START
    plan.time.end = _norm_day(plan.time.end, end=True) or DATA_END
    if plan.time.start > plan.time.end:
        raise PlanError(f"time window is reversed: {plan.time.start} > {plan.time.end}")
    if plan.time.end < DATA_START or plan.time.start > DATA_END:
        raise PlanError(f"CovKG covers {DATA_START} to {DATA_END} only")
    plan.time.start, plan.time.end = max(plan.time.start, DATA_START), min(plan.time.end, DATA_END)
    return plan


def across_problem(cat: Catalog, main: str, other: str, level: str) -> str | None:
    """Why a condition from cuboid `other` cannot be matched to `main` observations, or None.

    Two cuboids meet only through members they SHARE: the same region member on the same day member.
    So both must be dated by day and share a geography level; a monthly or yearly cuboid cannot say
    which days (and so which weather) its counts belong to."""
    try:
        A, B = cat.cuboid(main), cat.cuboid(other)
    except KeyError as e:
        return str(e).strip('"')
    wa, wb = CUBOID_WORDS.get(main, main), CUBOID_WORDS.get(other, other)
    if not B.get("has_data"):
        return f"the {wb} cuboid holds no data"
    if not any(_reach(cat, o, level) for o in B.get("other_levels", [])):
        return f"{level} is not a dimension of the {wb} data"
    if A.get("time_level") != "day" or B.get("time_level") != "day":
        coarse = main if A.get("time_level") != "day" else other
        return (f"the {CUBOID_WORDS.get(coarse, coarse)} data is recorded per {cat.cuboid(coarse).get('time_level')}, "
                f"not per day, so it cannot be matched day by day with the {wb if coarse == main else wa} data")
    if not set(A.get("geo_levels", [])) & set(B.get("geo_levels", [])):
        return f"the {wa} and {wb} data share no geography level"
    return None


def level_words(level: str) -> str:
    """'minorOccupation' -> 'minor occupation group', 'thermalSubtype' -> 'thermal subtype'."""
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", level).lower()
    return {"minor occupation": "minor occupation group", "major occupation": "major occupation group"}.get(words, words)


# plain words for cuboids in messages (answer.py has the same list for its texts)
CUBOID_WORDS = {"spatiotemporal": "case", "vaccinehesitancy": "vaccine-hesitancy", "placeofdeath": "place-of-death",
                "airpollution": "air-pollution", "urbanicity": "urbanicity", "weather": "weather",
                "occupation": "occupation", "ethnicity": "ethnicity", "comorbidity": "comorbidity"}


def _across_days(cat: Catalog, plan: CubePlan, tl: str, countries: list[str], lower: bool) -> list[str]:
    """One sub-select per drill-across condition: the DISTINCT (region, day) pairs of the other cuboid whose
    class matches, for the countries asked and inside the window. Joined on ?region and ?t_day, an
    observation counts only if its own region had that class on its own day. DISTINCT keeps the join from
    multiplying rows where the other cuboid holds several observations for one region and day.

    Uncorrelated on purpose: a FILTER EXISTS ran once per observation and took minutes on the mirror."""
    out = []
    for a in plan.across:
        B = cat.cuboid(a["cuboid"])
        chain, var = _other_chain(cat, B, a["level"])
        body = [f"{_values('?country', countries)} ?geo_country <{cat.level('country')['name_attr']}> ?country .",
                _geo_branches(cat, B, {"country"}),
                f"?o <{cat.level(tl)['iri']}> ?t_{tl} . ?t_{tl} <{cat.level(tl)['name_attr']}> ?tn .",
                _window(tl, plan.time.start, plan.time.end, lower), chain]
        if a.get("values"):
            body.append(_member_match(var, cat, a["level"], a["values"], f"af_{a['level']}"))
        body = " ".join(body)
        if a.get("group"):
            # "by temperature": each region-day brings its class name; GROUP BY region and day keeps ONE
            # class per region-day (the join never multiplies an observation)
            body += f" {var} <{cat.level(a['level'])['name_attr']}> ?acls_name ."
            out.append(f"{{ SELECT ?region ?t_{tl} (MIN(?acls_name) AS ?across_{a['level']}) "
                       f"WHERE {{ GRAPH <{B['graph']}> {{ {body} }} }} GROUP BY ?region ?t_{tl} }}")
        else:
            out.append(f"{{ SELECT DISTINCT ?region ?t_{tl} WHERE {{ GRAPH <{B['graph']}> {{ {body} }} }} }}")
    return out


# =========================================================================== SPARQL pieces

def lit(s: str) -> str:
    return json.dumps(str(s), ensure_ascii=False)


def _values(var: str, items: list[str]) -> str:
    return f"VALUES {var} {{ {' '.join(lit(x) for x in items)} }}"


def _layout(C: dict) -> str:
    return C.get("value_layout", {}).get("layout", "single")


def _shares_valid(plan: CubePlan, cat: Catalog) -> bool:
    """In a replicated cuboid one region-day carries several members of the other dimensions (air
    pollution: one band PER POLLUTANT), so shares across them are not shares of cases, unless a filter
    on the parent level (a pollutant) leaves one member per region-day."""
    C = cat.cuboid(plan.cuboid)
    if _layout(C) != "replicated" or plan.group_by in GEO:
        return True
    parent = (cat.level(plan.group_by).get("parent") or {}).get("level")
    return bool(parent and parent in plan.filters)


def _member_match(var: str, cat: Catalog, level: str, values: list[str], tag: str) -> str:
    """Members by name literal, or by full IRI (IRIs hold two '#', so STR() is compared)."""
    iris = [v for v in values if v.startswith("http")]
    names = [v for v in values if not v.startswith("http")]
    triple = f"{var} <{cat.level(level)['name_attr']}> ?{tag} ."
    if not iris:                                   # VALUES joins faster than a FILTER
        return f"{triple} {_values('?' + tag, names)}"
    conds = [f"STR({var}) IN ({', '.join(lit(i) for i in iris)})"]
    if names:
        conds.append(f"?{tag} IN ({', '.join(lit(n) for n in names)})")
    return f"{triple} FILTER({' || '.join(conds)})"


def _geo_branches(cat: Catalog, C: dict, needed: set[str]) -> str:
    """UNION of one branch per grain that can reach every needed geography level.

    TOP-DOWN on purpose: each branch starts from the (already bound) country or region and walks DOWN
    to the observations. Measured on the mirror: Italy by month 4.3 s top-down, 64.7 s bottom-up."""
    branches = []
    for g in C["geo_levels"]:
        chain_up = [g] + cat.ancestors(g)
        if not needed <= set(chain_up):
            continue
        top = max(needed, key=chain_up.index)
        steps, cur = [], g
        while cur != top:
            par = cat.level(cur)["parent"]
            steps.append(f"?geo_{cur} <{par['rollup']}> ?geo_{par['level']} .")
            cur = par["level"]
        triples = list(reversed(steps)) + [f"?o <{cat.level(g)['iri']}> ?geo_{g} .", f"BIND(?geo_{g} AS ?region)"]
        branches.append("{ " + " ".join(triples) + " }")
    if not branches:
        raise PlanError(f"no grain of {C['dataset'].rsplit('#', 1)[-1]} reaches {sorted(needed)}")
    return " UNION ".join(branches)


def _other_chain(cat: Catalog, C: dict, level: str) -> tuple[str, str]:
    """Observation -> a non-geographic, non-time level; returns (pattern, var).

    Like geography, these dimensions have MIXED GRAIN: in the place-of-death cuboid an observation
    carries EITHER a subtype (Inpatient, Nursing home ...) OR only a type (Other, Unknown). So the
    pattern is a UNION with one branch per level of the cuboid that reaches `level`: measured on the
    mirror, the direct branch alone found 16,961 US deaths, the union 912,838.

    The branches are EXCLUSIVE: an occupation observation carries an individual, a minor AND a major
    occupation at once, so a plain UNION would count it once per level it carries. Each branch therefore
    skips observations that a finer branch already covers (FILTER NOT EXISTS)."""
    bases = [b for b in C["other_levels"] if _reach(cat, b, level)]
    bases.sort(key=lambda b: -len(cat.ancestors(b)))              # finest first
    branches = []
    for i, base in enumerate(bases):
        tag = f"b{i}"
        var = lambda lv: f"?x_{level}" if lv == level else f"?x{tag}_{lv}"          # noqa: E731
        # "a finer level exists" means a REAL member: rows also carry EMPTY placeholder members (no name)
        # for the levels that do not apply (Slovakia's occupation rows: an empty individual occupation;
        # place-of-death rows: an empty type next to a real subtype). A bare existence test dropped them.
        finer = "".join(f" FILTER NOT EXISTS {{ ?o <{cat.level(f)['iri']}> ?not_{tag}_{j} . "
                        f"?not_{tag}_{j} <{cat.level(f)['name_attr']}> ?not_{tag}_{j}_name }}"
                        for j, f in enumerate(bases[:i]))
        t = [f"?o <{cat.level(base)['iri']}> {var(base)} .{finer}"]
        cur = base
        while cur != level:
            par = cat.level(cur)["parent"]
            t.append(f"{var(cur)} <{par['rollup']}> {var(par['level'])} .")
            cur = par["level"]
        branches.append(" ".join(t))
    if not branches:
        raise PlanError(f"{level} is not reachable in this cuboid")
    pattern = branches[0] if len(branches) == 1 else " UNION ".join(f"{{ {b} }}" for b in branches)
    return pattern, f"?x_{level}"


def _month_names(start: str, end: str) -> list[str]:
    y, m = int(start[:4]), int(start[5:7])
    out = []
    while (y, m) <= (int(end[:4]), int(end[5:7])):
        out.append(f"{y % 100:02d}-{MON[m - 1]}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def coarse_time_levels(C: dict) -> dict[str, int]:
    """Levels at which some rows are dated ONLY (US occupation deaths: by year, with an empty day)."""
    return (C.get("time_grains") or {}).get("coarser_only") or {}


def _time_triples(cat: Catalog, C: dict, bucket: str | None, start: str | None = None,
                  lower: bool = True) -> tuple[str, str]:
    """Observation -> its time member name ?tn (finest level) and, if asked, the bucket name ?bucket.

    Rows dated only by a coarser level (a year) get a second UNION branch: ?tn becomes the last day of
    that year, and the row counts only if the WHOLE year lies inside the window (a yearly figure cannot
    be split into months), and never in a trend finer than that level."""
    tl = C["time_level"]
    t = [f"?o <{cat.level(tl)['iri']}> ?t_{tl} . ?t_{tl} <{cat.level(tl)['name_attr']}> ?tn ."]
    if bucket and bucket != tl:
        cur = tl
        while cur != bucket:
            par = cat.level(cur)["parent"]
            t.append(f"?t_{cur} <{par['rollup']}> ?t_{par['level']} .")
            cur = par["level"]
        t.append(f"?t_{bucket} <{cat.level(bucket)['name_attr']}> ?bucket .")
    elif bucket:
        t.append("BIND(?tn AS ?bucket)")
    fine = " ".join(t)
    branches = []
    if tl == "day":
        for coarse in coarse_time_levels(C):
            if coarse != "year" or (bucket and bucket != "year"):
                continue
            Y = cat.level("year")
            b = [f"?o <{cat.level(tl)['iri']}> ?t_{tl} . FILTER NOT EXISTS {{ ?t_{tl} <{cat.level(tl)['name_attr']}> ?no_day }}",
                 f"?o <{Y['iri']}> ?t_y . ?t_y <{Y['name_attr']}> ?yr . BIND(CONCAT(?yr, \"-12-31\") AS ?tn)"]
            if lower and start:
                b.append(f"FILTER(CONCAT(?yr, \"-01-01\") >= {lit(start)})")
            if bucket == "year":
                b.append("BIND(?yr AS ?bucket)")
            branches.append(" ".join(b))
    if not branches:
        return fine, tl
    return " UNION ".join(f"{{ {x} }}" for x in [fine] + branches), tl


def _window(tl: str, start: str, end: str, lower: bool = True) -> str:
    if tl == "day":
        return f'FILTER(?tn <= {lit(end)}' + (f' && ?tn >= {lit(start)})' if lower else ")")
    if tl == "month":
        return _values("?tn", _month_names(start if lower else DATA_START, end))
    if tl == "year":
        return _values("?tn", [str(y) for y in range(int((start if lower else DATA_START)[:4]), int(end[:4]) + 1)])
    raise PlanError(f"unsupported time level {tl}")


def _before(tl: str, start: str) -> str:
    """SPARQL condition: the time member lies before the window start."""
    if tl == "day":
        return f"?tn < {lit(start)}"
    before = (_month_names(DATA_START, start)[:-1] if tl == "month"
              else [str(y) for y in range(int(DATA_START[:4]), int(start[:4]))])
    return f"?tn IN ({', '.join(lit(m) for m in before)})" if before else "false"


def _measure_value(cat: Catalog, plan: CubePlan, countries: list[str]) -> str:
    """?raw / ?v for the measure, after the data-quality rules (mirror/audit.py, docs/DESIGN_V2.md §2.6):
    - a record holding a total with its parts (comorbidity: age groups + all ages): its LARGEST value;
    - values the audit found to be copied from another data set (dq:drop<Measure>) are skipped;
    - records quarantined for this measure (dq:quarantined<Measure>) are skipped.
    The checks are added only where the audit found something for this cuboid and these countries."""
    m = cat.measure(plan.measure)["iri"]
    q = cat.quality(plan.cuboid, plan.measure, countries)
    if q["rule"] == "max_is_total":
        out = (f'{{ SELECT ?o (MAX(xsd:decimal(?r0)) AS ?v) WHERE {{ ?o <{m}> ?r0 . FILTER(?r0 != "") }} GROUP BY ?o }} '
               f'BIND(STR(?v) AS ?raw)')
    else:
        out = f'?o <{m}> ?raw . FILTER(?raw != "") BIND(xsd:decimal(?raw) AS ?v)'
    if q["drop_values"]:
        out += f' MINUS {{ GRAPH <{QUALITY_GRAPH}> {{ ?o <{QUALITY_NS}drop{plan.measure}> ?raw }} }}'
    if q["quarantine"]:
        out += f' MINUS {{ GRAPH <{QUALITY_GRAPH}> {{ ?o <{QUALITY_NS}quarantined{plan.measure}> ?why }} }}'   # an anti-join: FILTER NOT EXISTS per row cost +60% on whole-US queries, MINUS ~0
    return out


def _body(plan: CubePlan, cat: Catalog, countries: list[str], bucket: str | None,
          lower_bound: bool, group_var: str | None, series_var: str | None,
          stamp: bool = False) -> tuple[str, list[str]]:
    """The WHERE body shared by all templates. Returns (body, extra series-key variables)."""
    C = cat.cuboid(plan.cuboid)
    roles = [lv for lv in (plan.group_by, plan.series_by) if lv] + list(plan.filters)
    needed = {lv for lv in roles if lv in GEO} | {"country"}
    # Bound things first (country, named regions), then the walk down to the observations.
    parts = [f"{_values('?country', countries)} ?geo_country <{cat.level('country')['name_attr']}> ?country ."]
    for lvl, vals in plan.filters.items():
        if lvl in GEO and lvl != "country":
            parts.append(_member_match(f"?geo_{lvl}", cat, lvl, vals, f"f_{lvl}"))
    parts.append(_geo_branches(cat, C, needed))
    for lvl, vals in plan.filters.items():
        if lvl in GEO:
            continue
        else:
            t, var = _other_chain(cat, C, lvl)
            parts += [t, _member_match(var, cat, lvl, vals, f"f_{lvl}")]
    # conditions from another cuboid: BEFORE the binds below, which read the class they bring
    parts += _across_days(cat, plan, C["time_level"], countries, lower_bound)
    across_group = {a["level"] for a in plan.across if a.get("group")}
    for role_level, out_var in ((plan.group_by, group_var), (plan.series_by, series_var)):
        if role_level and out_var and role_level in across_group:
            # the class comes from the other cuboid's sub-select (its names live in that graph only)
            parts.append(f"BIND(?across_{role_level} AS {out_var}) BIND(?across_{role_level} AS {out_var}_name)")
            continue
        if role_level and out_var:
            if role_level in GEO:
                src = f"?geo_{role_level}"
            else:
                t, src = _other_chain(cat, C, role_level)
                parts.append(t)
            parts.append(f"BIND({src} AS {out_var}) {out_var} <{cat.level(role_level)['name_attr']}> {out_var}_name .")
    tt, tl = _time_triples(cat, C, bucket, plan.time.start, lower_bound)
    parts += [tt, _window(tl, plan.time.start, plan.time.end, lower_bound)]
    parts.append(_measure_value(cat, plan, countries))
    if stamp:
        # "<sortable time>|<value>": the lexicographic MAX of these is the LATEST value (see
        # _last_value_sparql). Days: the ISO name sorts already. Months and years ('20-Jan' does not
        # sort): the zero-padded ID, which counts up in time order (month 13 = 21-Jan).
        if tl == "day":
            parts.append('BIND(CONCAT(?tn, "|", ?raw) AS ?stamp)')
        else:
            parts.append(f'?t_{tl} <{cat.level(tl)["id_attr"]}> ?tid . '
                         f'BIND(CONCAT(SUBSTR(CONCAT("00000000", ?tid), STRLEN(?tid) + 1), "|", ?raw) AS ?stamp)')
    # A running total is one series per region, and also per member of the other dimensions when
    # those split a region's observations (occupation: yes; weather: no, it is a daily attribute).
    extra = []
    for o in (C["other_levels"] if _layout(C) == "split" else []):
        if f"?x_{o}" not in " ".join(parts):
            # OPTIONAL: with mixed grain an observation may lack this level; it must not be dropped
            parts.append(f"OPTIONAL {{ ?o <{cat.level(o)['iri']}> ?x_{o} }}")
        extra.append(f"?x_{o}")
    body = f"GRAPH <{C['graph']}> {{\n    " + "\n    ".join(parts) + "\n  }"
    return body, extra


def build(plan: CubePlan, cat: Catalog) -> tuple[list[Part], dict[str, str], list[str]]:
    """Validated plan -> one SPARQL query per semantics group. Pure: no store access."""
    C = cat.cuboid(plan.cuboid)
    caveats: list[str] = []
    countries = list(C.get("countries_with_data", []))
    if "country" in plan.filters:
        asked = plan.filters["country"]
        missing = [c for c in asked if c not in countries]
        if missing:
            caveats.append(f"no {plan.cuboid} data for: {', '.join(missing)}")
        countries = [c for c in countries if c in asked]
    else:
        if "continent" in plan.filters and cat.members:   # a continent narrows them too ("Asia": India only)
            inside = {m["name"] for m in cat.members_of("country")
                      if set(cat.member_path(m["iri"])[1:]) & set(plan.filters["continent"])}
            countries = [c for c in countries if c in inside]
        for lvl, depth in (("adm2", 2), ("adm1", 1)):    # a region filter narrows the countries
            if lvl in plan.filters and cat.members:
                found = set()
                for m in cat.members_of(lvl):
                    if m["name"] in plan.filters[lvl] or m["iri"] in plan.filters[lvl]:
                        path = cat.member_path(m["iri"])
                        if len(path) > depth:
                            found.add(path[depth])
                if found:
                    countries = [c for c in countries if c in found]
    needed_geo = {lv for lv in [plan.group_by, plan.series_by, *plan.filters] if lv in GEO}
    usable = [c for c in countries if any(g in cat.grain(plan.cuboid, c) and needed_geo <= {g, *cat.ancestors(g)}
                                          for g in C["geo_levels"])]
    dropped = sorted(set(countries) - set(usable))
    if dropped:
        caveats.append(f"left out (recorded only at a coarser level than {', '.join(sorted(needed_geo))}): "
                       + ", ".join(dropped))
    # countries record different levels of one dimension (occupation: US individual occupations, Slovakia
    # minor groups, Turkey major groups): a country without the level asked would silently count 0
    from_other = {a["level"] for a in plan.across}            # checked against the OTHER cuboid below
    for lv in dict.fromkeys(x for x in [plan.group_by, plan.series_by, *plan.filters]
                            if x and x not in GEO and x not in from_other):
        if cat.level(lv).get("dimension") == "time":
            continue
        lacking = [c for c in usable if not cat.records(plan.cuboid, lv, c)]
        if not lacking:
            continue
        dim = cat.level(lv).get("dimension")
        has = "; ".join(f"{c} records {' and '.join(level_words(x) for x in cat.recorded_levels(plan.cuboid, c, dim)) or 'none'}"
                        for c in lacking)
        usable = [c for c in usable if c not in lacking]
        if not usable:
            raise PlanError(f"{', '.join(lacking)} {'does' if len(lacking) == 1 else 'do'} not record {level_words(lv)}s "
                            f"in CovKG's {CUBOID_WORDS.get(plan.cuboid, plan.cuboid)} data ({has})")
        caveats.append(f"left out, as they do not record {level_words(lv)}s: {has}")
    caveats += cat.quality_notes(plan.cuboid, plan.measure, usable, plan.time.start, plan.time.end)
    # a country whose series in this cuboid only repeats another data set's records (Turkey's "core" cases are
    # its occupation records): the numbers are not what they claim to be, so the country is left out and named
    derived = cat.derived(plan.cuboid, plan.measure)
    gone = [c for c in usable if c in derived]
    if gone:
        why = "; ".join(f"{c}'s {CUBOID_WORDS.get(plan.cuboid, plan.cuboid)} data only repeats its "
                        f"{CUBOID_WORDS.get(derived[c]['source'], derived[c]['source'])} records, so it does not give "
                        f"{c}'s {'deaths' if plan.measure == 'Deaths' else 'cases'}" for c in gone)
        usable = [c for c in usable if c not in gone]
        if not usable:
            raise PlanError(why)
        caveats.append("left out: " + why)
    # a country can hold data for one measure only (Slovakia's occupation rows: cases, no deaths): such a
    # country is left out and SAID so; otherwise a sum of nothing would read "no deaths were recorded"
    cov_m = C.get("coverage", {}).get(plan.measure)
    if cov_m:
        no_measure = [c for c in usable if c not in cov_m]
        if no_measure:
            word = "deaths" if plan.measure == "Deaths" else "case counts"
            caveats.append(f"{', '.join(no_measure)}: CovKG's {CUBOID_WORDS.get(plan.cuboid, plan.cuboid)} data holds no {word} for "
                           + ("it" if len(no_measure) == 1 else "them"))
            usable = [c for c in usable if c not in no_measure]
            if not usable:
                raise PlanError(f"CovKG's {CUBOID_WORDS.get(plan.cuboid, plan.cuboid)} data holds no {word} for "
                                f"{', '.join(no_measure)}")
    # drill-across: only countries that the other cuboid also covers, by day
    for a in plan.across:
        B = cat.cuboid(a["cuboid"])
        cov_b = {c for m in B.get("coverage", {}).values() for c, e in m.items() if e.get("first")}
        daily = {c for c in usable if not cov_m or cov_m.get(c, {}).get("first")}
        keep = [c for c in usable if c in daily and (not cov_b or c in cov_b)]
        gone = [c for c in usable if c not in keep]
        wb = CUBOID_WORDS.get(a["cuboid"], a["cuboid"])
        if gone:
            why = [f"{c} ({'no ' + wb + ' data' if cov_b and c not in cov_b else 'recorded per year, not per day'})"
                   for c in gone]
            caveats.append(f"left out, as they cannot be matched with the {wb} data: " + ", ".join(why))
        usable = keep
        if not usable and gone:
            raise AcrossError(f"the {wb} data cannot be matched: " + "; ".join(
                f"{c} has {'no ' + wb + ' data' if cov_b and c not in cov_b else plan.measure.lower() + ' recorded per year only, not per day'}"
                for c in gone))
    if not usable:
        if dropped:
            grains = sorted({g for c in dropped for g in cat.grain(plan.cuboid, c)})
            raise PlanError(f"{', '.join(dropped)} {'is' if len(dropped) == 1 else 'are'} recorded only by "
                            f"{' / '.join(LEVEL_NAMES.get(g, g) for g in grains)} in CovKG, so "
                            f"{'it' if len(dropped) == 1 else 'they'} cannot be split by "
                            f"{' / '.join(LEVEL_NAMES.get(g, g) for g in sorted(needed_geo))}")
        raise PlanError("no country in this cuboid has data matching the request" + (f" ({caveats[0]})" if caveats else ""))

    semantics, groups = {}, {"per_period": [], "cumulative": []}
    assumed = []
    cov = C.get("coverage", {}).get(plan.measure, {})
    for c in usable:
        s = cat.semantics(plan.cuboid, plan.measure, c)
        if s not in ("per_period", "cumulative"):
            yearly_only = bool(cov.get(c, {}).get("year_only")) and not cov.get(c, {}).get("first")
            if not yearly_only:                      # one value per year is neither: nothing to warn about
                assumed.append(c)
            s = "per_period"
        semantics[c] = s
        groups[s].append(c)
    if assumed:
        caveats.append(f"{', '.join(assumed)}: too little data to tell daily counts from running totals, so "
                       f"{'its' if len(assumed) == 1 else 'their'} values were added up as daily counts")

    # rows dated only by a coarser level (US occupation deaths: by year) take part only when whole years
    # are asked and the trend is not finer than that level; say so when they are left out
    for coarse in coarse_time_levels(C):
        cov = C.get("coverage", {}).get(plan.measure, {})
        affected = [c for c in usable if cov.get(c, {}).get(f"{coarse}_only")]
        whole = plan.time.start[5:] == "01-01" and plan.time.end[5:] == "12-31"
        finer = plan.op == "trend" and plan.time.grain != coarse
        if affected and (not whole or finer):
            caveats.append(f"{', '.join(affected)}: {plan.measure.lower()} here are recorded per {coarse} only, so they "
                           f"count only for whole {coarse}s" + (" and cannot be shown per " + plan.time.grain if finer else
                                                                 "; the window asked is not a whole " + coarse))

    # Running totals split or filtered by an attribute that CHANGES over time (a region's daily
    # temperature or air-quality band) need day-by-day differences first; a FIXED attribute (a county's
    # urbanicity) works region by region with the normal running-total query.
    changing = [lv for lv in [plan.group_by, plan.series_by, *plan.filters]
                if lv and lv not in GEO and cat.level(lv).get("dimension") != "time" and _changes(cat, C, lv)]
    changing += [a["level"] for a in plan.across]          # another cuboid's daily class: always per day
    parts = []
    for sem, cs in groups.items():
        if not cs:
            continue
        if sem == "cumulative" and changing:
            a, b = _daily_sparql(plan, cat, cs)
            parts.append(Part("cumulative_daily", cs, a, b))
        else:
            parts.append(Part(sem, cs, (_trend_sparql if plan.op == "trend" else _group_sparql)(plan, cat, cs, sem)))
    return parts, semantics, caveats


def _changes(cat: Catalog, C: dict, level: str) -> bool:
    """Does `level` change over time for a region? Unknown counts as changing (the safe assumption)."""
    dyn = C.get("attribute_dynamics") or {}
    bases = [b for b in C["other_levels"] if _reach(cat, b, level)]
    return any(dyn.get(b, "changes") == "changes" for b in bases) or not bases


def _daily_sparql(plan: CubePlan, cat: Catalog, countries: list[str]) -> tuple[str, str]:
    """Two queries for running totals with a changing attribute (differenced in pandas, see execute):
    A: each region's value per time member, from the data start up to the window end (geography only);
    B: the region and time members inside the window that match the attribute filters / groups."""
    import dataclasses
    geo_f = {k: v for k, v in plan.filters.items() if k in GEO}
    geo_g = plan.group_by if plan.group_by in GEO else None
    geo_s = plan.series_by if plan.series_by in GEO else None
    pa = dataclasses.replace(plan, filters=geo_f, group_by=geo_g, series_by=geo_s, across=[])
    body_a, _ = _body(pa, cat, countries, None, False, "?grp" if geo_g else None, "?ser" if geo_s else None)
    keys_a = " ".join(["?region", "?tn"] + (["?grp", "?grp_name"] if geo_g else []) + (["?ser", "?ser_name"] if geo_s else []))
    a = f"SELECT {keys_a} (MAX(?v) AS ?val) WHERE {{\n  {body_a}\n}}\nGROUP BY {keys_a}"
    attr_g = plan.group_by if plan.group_by and plan.group_by not in GEO else None
    attr_s = plan.series_by if plan.series_by and plan.series_by not in GEO else None
    pb = dataclasses.replace(plan, group_by=attr_g, series_by=attr_s)
    body_b, _ = _body(pb, cat, countries, None, True, "?grp" if attr_g else None, "?ser" if attr_s else None)
    keys_b = " ".join(["?region", "?tn"] + (["?grp", "?grp_name"] if attr_g else []) + (["?ser", "?ser_name"] if attr_s else []))
    b = f"SELECT DISTINCT {keys_b} WHERE {{\n  {body_b}\n}}"
    return a, b


def _group_sparql(plan: CubePlan, cat: Catalog, countries: list[str], sem: str) -> str:
    if sem == "per_period":
        body, _ = _body(plan, cat, countries, None, True, "?grp", None)
        if _layout(cat.cuboid(plan.cuboid)) == "replicated":     # count each region and time member once
            keys = "?grp ?grp_name ?region ?tn"
            return (f"SELECT ?grp ?grp_name (SUM(?v1) AS ?value) WHERE {{\n"
                    f"  {{ SELECT {keys} (MAX(?v) AS ?v1) WHERE {{\n  {body}\n    }} GROUP BY {keys} }}\n}}\n"
                    f"GROUP BY ?grp ?grp_name")
        return (f"SELECT ?grp ?grp_name (SUM(?v) AS ?value) WHERE {{\n  {body}\n}}\n"
                f"GROUP BY ?grp ?grp_name")
    body, extra = _body(plan, cat, countries, None, False, "?grp", None, stamp=True)
    tl = cat.cuboid(plan.cuboid)["time_level"]
    return _last_value_sparql(["?grp", "?grp_name"], body, extra,
                              prev_cond=_before(tl, plan.time.start), out="value")


def _last_value_sparql(keys: list[str], body: str, extra: list[str], prev_cond: str | None, out: str) -> str:
    """Running totals: value at the LAST time member with data (per key, region and series), minus the
    value at the last member before the window when prev_cond is given; summed per key.

    One pass, no second lookup: every observation carries ?stamp = "<zero-padded time id>|<value>",
    so MAX(?stamp) is the latest observation and STRAFTER(..., "|") its value. (A first version
    fetched the value again by its date: correct, but the US states query then took 14 hours.)"""
    k = " ".join(keys)
    series = " ".join([k, "?region", *extra])
    prev_sel = f'(MAX(IF({prev_cond}, ?stamp, "")) AS ?sP)' if prev_cond else ""
    last = 'xsd:decimal(STRAFTER(?sL, "|"))'
    delta = f'{last} - COALESCE(xsd:decimal(STRAFTER(?sP, "|")), 0)' if prev_cond else last
    return (f"SELECT {k} (SUM({delta}) AS ?{out}) WHERE {{\n"
            f"  {{ SELECT {series} (MAX(?stamp) AS ?sL) {prev_sel} WHERE {{\n  {body}\n    }} GROUP BY {series} }}\n"
            f"}}\nGROUP BY {k}")


def _trend_sparql(plan: CubePlan, cat: Catalog, countries: list[str], sem: str) -> str:
    ser = "?ser" if plan.series_by else None
    if sem == "per_period":
        body, _ = _body(plan, cat, countries, plan.time.grain, True, None, ser)
        keys = "?bucket ?ser ?ser_name" if ser else "?bucket"
        if _layout(cat.cuboid(plan.cuboid)) == "replicated":     # count each region and time member once
            inner = f"{keys} ?region ?tn"
            return (f"SELECT {keys} (SUM(?v1) AS ?value) WHERE {{\n"
                    f"  {{ SELECT {inner} (MAX(?v) AS ?v1) WHERE {{\n  {body}\n    }} GROUP BY {inner} }}\n}}\n"
                    f"GROUP BY {keys}")
        return f"SELECT {keys} (SUM(?v) AS ?value) WHERE {{\n  {body}\n}}\nGROUP BY {keys}"
    # cumulative: the level reached by each bucket, from the data start (diffs are taken in pandas)
    body, extra = _body(plan, cat, countries, plan.time.grain, False, None, ser, stamp=True)
    keys = ["?bucket", "?ser", "?ser_name"] if ser else ["?bucket"]
    return _last_value_sparql(keys, body, extra, prev_cond=None, out="level")


# =========================================================================== execution

# Labels with flaws IN CovKG (docs/data_findings.md): shown corrected, matched by their real spelling.
DISPLAY_FIX = {"Metroplitan": "Metropolitan"}


def display_name(name) -> str:
    """'Hot ' -> 'Hot', 'Agree to  vaccinate' -> 'Agree to vaccinate', 'Metroplitan' -> 'Metropolitan'."""
    if not isinstance(name, str):
        return name
    s = re.sub(r"\s+", " ", name).strip()
    s = re.sub(r"(?<=[a-z])\?(?=\s)", "'", s)        # "Ships? Engineers" -> "Ships' Engineers" (a lost apostrophe)
    return DISPLAY_FIX.get(s, s)


def _label_duplicates(df: pd.DataFrame, cat: Catalog, name_col: str, iri_col: str) -> pd.DataFrame:
    """'Logan County' x 8 -> 'Logan County (Ohio)' ... using the member index."""
    # duplicates among distinct MEMBERS (a trend has one row per period for the same member)
    pairs = df[[iri_col, name_col]].drop_duplicates()
    dup_names = set(pairs.loc[pairs[name_col].duplicated(keep=False), name_col])
    dup = df[name_col].isin(dup_names)
    if dup.any() and cat.members:
        def label(r):
            path = cat.member_path(r[iri_col])
            return f"{r[name_col]} ({path[1]})" if len(path) > 1 else r[name_col]
        df.loc[dup, name_col] = df[dup].apply(label, axis=1)
    return df


def _run_daily(p: Part, plan: CubePlan, store, cat: Catalog, caveats: list) -> tuple[pd.DataFrame, float, bool]:
    """Running totals x a changing attribute: new values per region and day by differencing in pandas,
    then kept where that day's attribute matches (query B), then grouped like the other paths."""
    from store import QueryError
    C = cat.cuboid(plan.cuboid)
    tl = C["time_level"]
    try:
        ra = store.select(p.sparql, types={"val": "float", "tn": "string"})
        rb = store.select(p.sparql_attr, types={"tn": "string"})
    except QueryError as e:
        if "rows" in str(e):
            raise PlanError(f"{', '.join(p.countries)} report running totals, and splitting them by a daily attribute "
                            "needs every region's values day by day, which is too much here: narrow the question "
                            "to one state or region, or a shorter period") from None
        raise
    a, b = ra.df.copy(), rb.df.copy()
    a["k"] = a["tn"].map(lambda t: time_key(tl, t))
    a = a.sort_values(["region", "k"])
    a["new"] = a.groupby("region")["val"].diff().fillna(a["val"])     # first value: counted from the data start
    neg = int((a["new"] < 0).sum())
    if neg:
        caveats.append(f"{neg} falls in running totals (data corrections) counted as 0")
        a["new"] = a["new"].clip(lower=0)
    m = a.merge(b, on=["region", "tn"], how="inner", suffixes=("", "_b"))
    for col in ("grp", "grp_name", "ser", "ser_name"):               # the attribute side names the groups
        if f"{col}_b" in m:
            m[col] = m[f"{col}_b"]
    caveats.append(f"{', '.join(p.countries)}: running totals were turned into daily new values before "
                   "being matched with each day's attribute")
    if plan.op == "trend":
        g = plan.time.grain
        m["bucket"] = m["tn"].map(lambda t: _bucket_name(g, t) if tl == "day" else t)
        if "ser_name" not in m:
            m["ser"], m["ser_name"] = "", "all"
        out = m.groupby(["bucket", "ser", "ser_name"], as_index=False)["new"].sum().rename(columns={"new": "value"})
        return out[["bucket", "ser", "ser_name", "value"]], ra.seconds + rb.seconds, ra.cached and rb.cached
    if "grp" not in m:                                                # no group asked: one total
        m["grp"], m["grp_name"] = "", "all"
    out = m.groupby(["grp", "grp_name"], as_index=False)["new"].sum().rename(columns={"new": "value"})
    return out[["grp", "grp_name", "value"]], ra.seconds + rb.seconds, ra.cached and rb.cached


def execute(plan: CubePlan, store, cat: Catalog) -> PlanResult:
    plan = validate(plan, cat)
    parts, semantics, caveats = build(plan, cat)
    frames, secs, all_cached = [], 0.0, True
    for p in parts:
        if p.semantics == "cumulative_daily":
            df, s_, c_ = _run_daily(p, plan, store, cat, caveats)
            secs += s_
            all_cached &= c_
            frames.append(df)
            continue
        r = store.select(p.sparql, types={"value": "float", "level": "float", "bucket": "string"})
        secs += r.seconds
        all_cached &= r.cached
        df = r.df
        if plan.op == "trend":
            if "ser_name" not in df:
                df["ser"], df["ser_name"] = "", "all"
            if p.semantics == "cumulative":
                df = df.assign(k=df["bucket"].map(lambda b: time_key(plan.time.grain, b))).sort_values("k")
                df["value"] = df.groupby("ser")["level"].diff().fillna(df["level"])
                neg = int((df["value"] < 0).sum())
                if neg:
                    caveats.append(f"{neg} falls in running totals (data corrections) shown as 0")
                    df["value"] = df["value"].clip(lower=0)
                df = df.drop(columns=["level", "k"])
            frames.append(df[["bucket", "ser", "ser_name", "value"]])
        else:
            frames.append(df[["grp", "grp_name", "value"]])

    whole = None
    if plan.op == "trend":
        out = pd.concat(frames).groupby(["bucket", "ser", "ser_name"], as_index=False)["value"].sum()
        g = plan.time.grain
        lo, hi = time_key(g, _bucket_name(g, plan.time.start)), time_key(g, _bucket_name(g, plan.time.end))
        out["k"] = out["bucket"].map(lambda b: time_key(g, b))
        out = out[(out["k"] >= lo) & (out["k"] <= hi)].sort_values(["ser_name", "k"])
        out = _label_duplicates(out, cat, "ser_name", "ser") if plan.series_by else out
        out = out.rename(columns={"ser_name": "series"}).drop(columns=["k", "ser"]).reset_index(drop=True)
        out["period"] = out["bucket"].map(lambda b: time_key(g, b))
        out = out[["period", "bucket", "series", "value"]]
        out["series"] = out["series"].map(display_name)
    else:
        out = pd.concat(frames).groupby(["grp", "grp_name"], as_index=False)["value"].sum()
        out = _label_duplicates(out, cat, "grp_name", "grp")
        out = out.sort_values(["value", "grp_name"], ascending=[plan.order == "asc", True])
        total = out["value"].sum()                    # shares are of ALL groups, before top_n cuts
        if plan.top_n:
            out = out.head(int(plan.top_n))
        out = out.rename(columns={"grp_name": "group", "grp": "iri"})[["group", "value", "iri"]].reset_index(drop=True)
        out["group"] = out["group"].map(display_name)
        if plan.op in ("share", "breakdown"):
            if _shares_valid(plan, cat):
                out["share"] = (out["value"] / total * 100).round(2) if total else 0.0
                whole = float(total)
            else:
                out["share"] = float("nan")
                parent = (cat.level(plan.group_by).get("parent") or {}).get("level")
                caveats.append(f"each day's count is repeated for every {plan.group_by} it carries"
                               + (f" (one per {parent})" if parent else "")
                               + ": values are cases on days in that band and do not add up to a total"
                               + (f"; pick one {parent} for shares" if parent else ""))
    return PlanResult(plan, out, parts, caveats, semantics, round(secs, 3), all_cached, store.source, whole)


def _bucket_name(grain: str, iso_day: str) -> str:
    if grain == "day":
        return iso_day
    if grain == "month":
        return f"{iso_day[2:4]}-{MON[int(iso_day[5:7]) - 1]}"
    return iso_day[:4]
