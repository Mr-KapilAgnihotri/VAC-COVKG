"""
ENTITY LINKING: finds places, other members (pollutants, races, diseases ...), measures and dates in the
user's text and maps them to CovKG members, using the generated member index (data/member_index.json).

    "Compare Bavaria and Lombardy in spring 2021"  ->
        places [adm1 Bavaria, adm1 Lombardy], start 2021-03-01, end 2021-05-31

How (the method of the prototype, on the new vocabulary):
  1. every member gets ALIASES: its name folded (lower-case, accents and umlauts removed, punctuation
     dropped), a bare form ("Pisa (PI)" -> "pisa", "Logan County" -> "logan"), and hand-written
     synonyms (USA, Holland, PM2.5, NO2 ...);
  2. the question is scanned for the LONGEST alias first, whole words only;
  3. leftover words are fuzzy-matched (rapidfuzz, score >= 86) to tolerate typos ("Bavarai"), for
     geography only (band names such as "High" or "Good" are ordinary words);
  4. collisions are resolved by context: a place named together with its parent wins ("Logan County,
     Ohio"); a level word decides between levels ("Washington state"); otherwise the higher level wins
     across levels, and a same-level tie is reported as AMBIGUOUS so the chatbot can ask.
Deterministic, no LLM, a few milliseconds.
"""
from __future__ import annotations

import calendar
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, timedelta

from rapidfuzz import fuzz, process

FIRST, LAST = date(2020, 1, 1), date(2022, 12, 31)
GEO_LEVELS = ("continent", "country", "adm1", "adm2")
GEO_RANK = {lvl: i for i, lvl in enumerate(GEO_LEVELS)}          # lower = higher in the hierarchy
TIME_LEVELS = ("day", "month", "year")

# synonym -> (level, member name exactly as in CovKG)
ALIASES = {
    "us": ("country", "United States"), "usa": ("country", "United States"), "u s": ("country", "United States"),
    "u s a": ("country", "United States"), "america": ("country", "United States"),
    "united states of america": ("country", "United States"), "the states": ("country", "United States"),
    "uk": ("country", "United Kingdom"), "britain": ("country", "United Kingdom"),
    "great britain": ("country", "United Kingdom"), "england": ("country", "United Kingdom"),
    "holland": ("country", "Netherlands"), "the netherlands": ("country", "Netherlands"),
    "deutschland": ("country", "Germany"), "italia": ("country", "Italy"), "turkiye": ("country", "Turkey"),
    "osterreich": ("country", "Austria"), "oesterreich": ("country", "Austria"), "sverige": ("country", "Sweden"),
    "hrvatska": ("country", "Croatia"), "polska": ("country", "Poland"), "espana": ("country", "Spain"),
    "bayern": ("adm1", "Bavaria"), "nrw": ("adm1", "North Rhine-Westphalia"),
    "nordrhein westfalen": ("adm1", "North Rhine-Westphalia"), "baden wuerttemberg": ("adm1", "Baden-Wurttemberg"),
    "lombardia": ("adm1", "Lombardy"), "andalucia": ("adm1", "Andaluc�a"), "andalusia": ("adm1", "Andaluc�a"),
    "nyc": ("adm2", "New York City"),
    "pm2 5": ("pollutant", "Particulate Matter 2.5"), "pm 2 5": ("pollutant", "Particulate Matter 2.5"),
    "pm25": ("pollutant", "Particulate Matter 2.5"), "fine particles": ("pollutant", "Particulate Matter 2.5"),
    "fine particulate matter": ("pollutant", "Particulate Matter 2.5"),
    "pm10": ("pollutant", "Particulate Matter 10"), "pm 10": ("pollutant", "Particulate Matter 10"),
    "no2": ("pollutant", "Nitrogen dioxide"), "so2": ("pollutant", "Sulfur dioxide"),
    "ozone": ("pollutant", "Ground-level Ozone"), "o3": ("pollutant", "Ground-level Ozone"),
    "metropolitan": ("urbanicityType", "Metroplitan"), "urban": ("urbanicityType", "Metroplitan"),
    "non metropolitan": ("urbanicityType", "Nonmetropolitan"), "rural": ("urbanicityType", "Nonmetropolitan"),
    "nonmetro": ("urbanicityType", "Nonmetropolitan"),
    "hispanic": ("raceType", "Hispanic"), "latino": ("raceType", "Hispanic"),
    "non hispanic": ("raceType", "Nonhispanic"), "african american": ("race", "Black"),
    "native american": ("race", "Alaskan Native"), "pacific islander": ("race", "Hawaiian"),
    "nursing homes": ("deathPlaceSubtype", "Nursing home"), "care homes": ("deathPlaceSubtype", "Nursing home"),
    "care home": ("deathPlaceSubtype", "Nursing home"), "hospital": ("deathPlaceSubtype", "Inpatient"),
    "hospitals": ("deathPlaceSubtype", "Inpatient"), "at home": ("deathPlaceSubtype", "Home of decedent"),
    "hospice": ("deathPlaceSubtype", "Hospice facility"), "dementia": ("diseaseSubtype", "Vascular and unspecified dementia"),
    "alzheimer s": ("diseaseSubtype", "Alzheimer disease"), "alzheimers": ("diseaseSubtype", "Alzheimer disease"),
    "pneumonia": ("diseaseSubtype", "Influenza and pneumonia"), "flu": ("diseaseSubtype", "Influenza and pneumonia"),
    "cancer": ("diseaseSubtype", "Malignant neoplasms"), "hypertension": ("diseaseSubtype", "Hypertensive diseases"),
    "heart disease": ("diseaseSubtype", "Ischemic heart disease"), "kidney failure": ("diseaseSubtype", "Renal failure"),
}

# Phrases that name SEVERAL members (domain vocabulary, ISCO-08 occupation groups and survey ranges)
MULTI_ALIASES = {
    "medical professions": [("submajorOccupation", "Health Professionals"),
                            ("submajorOccupation", "Health Associate Professionals")],
    "medical professionals": [("submajorOccupation", "Health Professionals"),
                              ("submajorOccupation", "Health Associate Professionals")],
    "health workers": [("submajorOccupation", "Health Professionals"),
                       ("submajorOccupation", "Health Associate Professionals")],
    "healthcare workers": [("submajorOccupation", "Health Professionals"),
                           ("submajorOccupation", "Health Associate Professionals")],
    "available after one year": [("vaccineAvailabilityTimeRange", "Available after year from now")],
    "available after a year": [("vaccineAvailabilityTimeRange", "Available after year from now")],
    "available within a week": [("vaccineAvailabilityTimeRange", "Available within a week")],
    "available this week": [("vaccineAvailabilityTimeRange", "Available within a week")],
    "available anytime in 2021": [("vaccineAvailabilityTimeRange", "Available anytime during 2021")],
    "available during 2021": [("vaccineAvailabilityTimeRange", "Available anytime during 2021")],
}

# Ordinary words: never matched as a member on their own, and never fuzzy-matched.
STOPWORDS = set("""
cases case confirmed new total daily weekly monthly yearly deaths death died dead fatalities rate rates
compare comparison between versus vs trend trends over time show which what where when how many much most
least top highest lowest high low rank ranking county counties district districts state states province
provinces region regions country countries continent continents world global share percentage percent
proportion breakdown split by per with their and the for from into during week month year years day days
total all every each other unknown good bad hot cold cool warm moderate very strong weak wet dry air
first second third last next during since until before after spring summer autumn fall winter quarter half
early late mid chart graph plot map data covid coronavirus pandemic people population vaccine vaccines
weather temperature humidity wind rain pollution quality occupation occupations jobs race ethnicity disease
diseases place places urbanicity hesitancy survey show me give tell about please also only just same them they
those these it its this that then now
""".split())
# Words that are fine as members (races ...) but must not become the bare alias of a county:
# "White County" keeps "white county", but plain "white" means the race.
BARE_BLOCK = STOPWORDS | set("black white asian green union lake hill park grand clay hispanic gold".split())
LEVEL_WORDS = {
    "adm2": r"county|counties|district|districts|municipalit\w+|commune|parish|borough",
    "adm1": r"state|states|province|provinces|region|regions|land|lander|bundesland",
    "country": r"country|countries|nation|nations",
}
MEASURES = {
    "Deaths": r"deaths?|died|dying|fatalit\w+|mortality|killed|death toll",
    "Confirmed": r"cases?|confirmed|infections?|infected|positives?|incidence",
}
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
MONTHS.update({m.lower(): i for i, m in enumerate(calendar.month_abbr) if m})
MONTHS["sept"] = 9
SEASONS = {"spring": (3, 5), "summer": (6, 8), "autumn": (9, 11), "fall": (9, 11)}


def fold(text: str) -> str:
    t = text.lower().replace("ß", "ss").replace("�", "")
    t = t.replace("ä", "a").replace("ö", "o").replace("ü", "u")
    t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


@dataclass
class Entity:
    level: str
    name: str
    iri: str
    matched: str
    score: float = 100.0
    path: list = field(default_factory=list)        # [name, parent, grandparent ...]


@dataclass
class Extraction:
    places: list = field(default_factory=list)       # geography Entities, in question order
    members: list = field(default_factory=list)      # other-dimension Entities (pollutant, race ...)
    ambiguous: list = field(default_factory=list)    # [{"text":..., "candidates": [Entity, ...]}]
    measure: str | None = None
    start: str | None = None
    end: str | None = None
    numbers: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    explicit: set = field(default_factory=set)       # which slots the text stated: places, members, measure, time


class EntityLinker:
    def __init__(self, catalog):
        self.cat = catalog
        self.by_iri = {m["iri"]: m for m in catalog.members}
        self.alias: dict[str, list[str]] = {}         # folded alias -> member IRIs
        by_name: dict[tuple[str, str], list[str]] = {}
        for m in catalog.members:
            if m["level"] in TIME_LEVELS:
                continue
            by_name.setdefault((m["level"], m["name"]), []).append(m["iri"])
            for a in self._variants(m):
                self._add(a, m["iri"])
        for a, (lvl, name) in ALIASES.items():
            for iri in by_name.get((lvl, name), []):
                self._add(fold(a), iri)
        for a, targets in MULTI_ALIASES.items():
            for lvl, name in targets:
                for iri in by_name.get((lvl, name), []):
                    self._add(fold(a), iri)
        self.sorted_aliases = sorted(self.alias, key=len, reverse=True)
        self.max_words = max(len(a.split()) for a in self.alias)
        self.geo_aliases = [a for a in self.sorted_aliases
                            if any(self.by_iri[i]["level"] in GEO_LEVELS for i in self.alias[a]) and len(a) >= 4]

    @staticmethod
    def _variants(m: dict) -> list[str]:
        name, lvl = m["name"], m["level"]
        out = {fold(name)}
        bare = re.sub(r"\s*\(.*?\)", "", name)                       # "Pisa (PI)" -> "Pisa"
        bare = re.sub(r"\s+(County|Parish|Borough|Census Area|Municipality|city|City and Borough)$", "", bare)
        fb = fold(bare)
        if fb and (lvl != "adm2" or fb not in BARE_BLOCK):             # no bare "White" for White County
            out.add(fb)
        return [o for o in out if len(o) >= 2 and (o not in STOPWORDS or lvl in GEO_LEVELS and " " in o)]

    def _add(self, alias: str, iri: str) -> None:
        lst = self.alias.setdefault(alias, [])
        if iri not in lst:
            lst.append(iri)

    def _entity(self, iri: str, matched: str, score: float = 100.0) -> Entity:
        m = self.by_iri[iri]
        return Entity(m["level"], m["name"], iri, matched, score, self.cat.member_path(iri))

    # ------------------------------------------------------------------ members
    def _scan(self, text: str) -> list[tuple[int, str, list[str], float]]:
        """(position, matched text, candidate IRIs, score), exact matches first, then fuzzy.

        Exact matching looks up word n-grams (longest first) in the alias dictionary: one dict
        lookup per n-gram instead of one regex per alias (5,731 of them)."""
        taken = [False] * len(text)
        hits = []
        toks = [(mt.start(), mt.end(), mt.group()) for mt in re.finditer(r"[a-z0-9]+", text)]
        for n in range(min(self.max_words, len(toks)), 0, -1):
            for i in range(len(toks) - n + 1):
                s, e = toks[i][0], toks[i + n - 1][1]
                if any(taken[s:e]):
                    continue
                alias = " ".join(t[2] for t in toks[i:i + n])
                if alias in self.alias and alias not in STOPWORDS:
                    hits.append((s, alias, self.alias[alias], 100.0))
                    for k in range(s, e):
                        taken[k] = True
        words = [(mt.start(), mt.group()) for mt in re.finditer(r"[a-z]+", text)]
        for n in (3, 2, 1):
            for i in range(len(words) - n + 1):
                s = words[i][0]
                chunk = " ".join(w for _, w in words[i:i + n])
                e = s + len(chunk)
                if any(taken[s:e]) or len(chunk) < 5 or any(w in STOPWORDS for _, w in words[i:i + n]):
                    continue
                hit = process.extractOne(chunk, self.geo_aliases, scorer=fuzz.ratio, score_cutoff=85)
                # a typo keeps the word count and (almost always) the first letter: "Slovakiain" -> Slovakia.
                # Without this check "as well" matched Caswell County and filtered the answer to it.
                if hit and (len(hit[0].split()) != n or hit[0][0] != chunk[0]):
                    hit = None
                if hit:
                    hits.append((s, chunk, self.alias[hit[0]], hit[1]))
                    for k in range(s, e):
                        taken[k] = True
        return sorted(hits)

    def _resolve(self, text: str, hits) -> tuple[list[Entity], list[Entity], list[dict]]:
        places, members, ambiguous = [], [], []
        chosen_geo: set[str] = set()
        pending = []
        covered = {k for p, mt, _, _ in hits for k in range(p, p + len(mt))}
        # words that belong to no matched name: only these can qualify a neighbour ("Logan County, Ohio":
        # "county" is part of "Logan County", so it says nothing about Ohio)
        free_text = "".join(" " if k in covered else ch for k, ch in enumerate(text))
        for pos, matched, iris, score in hits:
            ents = [self._entity(i, matched, score) for i in iris]
            geo = [e for e in ents if e.level in GEO_LEVELS]
            other = [e for e in ents if e.level not in GEO_LEVELS]
            if other and not geo:
                # all candidates of ONE level ("medical professions" -> two occupation groups); not two
                # levels ("Cool" is both a thermal type and subtype): filters on two levels would intersect
                same = [e for e in other if e.level == other[0].level]
                members.extend(e for e in same if all(m.iri != e.iri for m in members))
                continue
            # a level word qualifies only the name right next to it: "Washington state", "state of Washington"
            prev = free_text[:pos].split()
            before = prev[-2:] if prev[-1:] == ["of"] else prev[-1:]     # "state of X" | "X state"
            near = " ".join(before + free_text[pos + len(matched):].split()[:1])
            for lvl, words in LEVEL_WORDS.items():
                if re.search(rf"\b({words})\b", near) and any(e.level == lvl for e in geo):
                    geo = [e for e in geo if e.level == lvl]
                    break
            top = min(GEO_RANK[e.level] for e in geo)
            geo = [e for e in geo if GEO_RANK[e.level] == top]  # across levels the higher level wins
            pending.append((matched, geo))
        names_in_text = {e.name for _, g in pending for e in g if len(g) == 1}
        context_only: set[str] = set()                      # parents named only to pick the right child
        for matched, geo in pending:
            if len(geo) > 1:                                # same level: a named parent decides
                by_parent = [e for e in geo if set(e.path[1:]) & names_in_text]
                if len(by_parent) == 1:
                    geo = by_parent
                    context_only |= set(geo[0].path[1:]) & names_in_text
            if len(geo) == 1:
                if geo[0].iri not in chosen_geo:
                    places.append(geo[0])
                    chosen_geo.add(geo[0].iri)
            else:
                ambiguous.append({"text": matched, "candidates": geo})
        # "Logan County, Ohio": Ohio only told us WHICH Logan County; it is not a place of its own
        places = [e for e in places if e.name not in context_only]
        return places, members, ambiguous

    # ------------------------------------------------------------------ main
    def extract(self, question: str) -> Extraction:
        text = fold(question)
        ex = Extraction()
        ex.places, ex.members, ex.ambiguous = self._resolve(text, self._scan(text))
        if ex.places or ex.ambiguous:
            ex.explicit.add("places")
        if ex.members:
            ex.explicit.add("members")
        for measure, pat in MEASURES.items():               # Deaths first: "deaths among cases" means deaths
            if re.search(rf"\b({pat})\b", question.lower()):
                ex.measure = measure
                ex.explicit.add("measure")
                break
        parse_time(question, ex)
        stripped = re.sub(r"\b(19|20)\d\d\b|\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{2,4}|\d+\.\d+", " ", question)
        ex.numbers = [int(n) for n in re.findall(r"(?<![\w.])(\d{1,3})(?![\w.])", stripped)]
        return ex


# ============================================================================ time
def _clamp(d: date) -> date:
    return min(max(d, FIRST), LAST)


def _month_end(y: int, m: int) -> date:
    return date(y, m, calendar.monthrange(y, m)[1])


def parse_time(question: str, ex: Extraction) -> None:
    """Dates, months, seasons, quarters, halves, years and ranges -> ex.start / ex.end (ISO)."""
    q = question.lower()
    months = "|".join(sorted(MONTHS, key=len, reverse=True))
    years = [int(y) for y in re.findall(r"\b(20[12]\d)\b", q)]
    default_year = years[0] if years else None

    def note_year(y):
        if y is None:
            ex.notes.append("no year given: 2020 assumed")
            return 2020
        return y

    pts: list[tuple[int, date, date]] = []          # (position, start, end) of every time expression
    taken = [False] * len(q)
    months_borrowed: set[int] = set()               # years a bare month took from elsewhere in the question

    def take(m):
        for i in range(*m.span()):
            taken[i] = True

    def free(m):
        return not any(taken[m.start():m.end()])

    for m in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", q):
        d = date(int(m[1]), int(m[2]), int(m[3]))
        pts.append((m.start(), d, d)); take(m)
    for m in re.finditer(r"\b(\d{1,2})[./](\d{1,2})[./](\d{2,4})\b", q):
        y = int(m[3]) + (2000 if len(m[3]) == 2 else 0)
        try:
            d = date(y, int(m[2]), int(m[1]))
            pts.append((m.start(), d, d)); take(m)
        except ValueError:
            pass
    for pat, order in ((rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({months})\.?,?\s+(20[12]\d)\b", "dmy"),
                       (rf"\b({months})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20[12]\d)\b", "mdy")):
        for m in re.finditer(pat, q):
            if not free(m):
                continue
            d_, mo = (m[1], m[2]) if order == "dmy" else (m[2], m[1])
            try:
                d = date(int(m[3]), MONTHS[mo], int(d_))
                pts.append((m.start(), d, d)); take(m)
            except ValueError:
                pass
    for m in re.finditer(r"\b(q[1-4]|first quarter|second quarter|third quarter|fourth quarter)\s+(?:of\s+)?(20[12]\d)\b", q):
        if free(m):
            k = {"q1": 1, "q2": 2, "q3": 3, "q4": 4, "first quarter": 1, "second quarter": 2,
                 "third quarter": 3, "fourth quarter": 4}[m[1]]
            y = int(m[2])
            pts.append((m.start(), date(y, 3 * k - 2, 1), _month_end(y, 3 * k))); take(m)
    for m in re.finditer(r"\b(first|second|1st|2nd) half (?:of )?(20[12]\d)\b", q):
        if free(m):
            y, h = int(m[2]), 1 if m[1] in ("first", "1st") else 2
            pts.append((m.start(), date(y, 1 if h == 1 else 7, 1), date(y, 6, 30) if h == 1 else date(y, 12, 31))); take(m)
    for m in re.finditer(r"\b(winter)\s+(?:of\s+)?(20[12]\d)(?:\s*[/-]\s*(?:20)?\d\d)?\b", q):
        if free(m):
            y = int(m[2])
            pts.append((m.start(), date(y, 12, 1), _month_end(y + 1, 2))); take(m)
            ex.notes.append(f"winter {y} = December {y} to February {y + 1}")
    for m in re.finditer(r"\b(spring|summer|autumn|fall)\s+(?:of\s+)?(20[12]\d)\b", q):
        if free(m):
            a, b = SEASONS[m[1]]
            y = int(m[2])
            pts.append((m.start(), date(y, a, 1), _month_end(y, b))); take(m)
    for m in re.finditer(rf"\b({months})\.?\s+(?:of\s+)?(20[12]\d)\b", q):
        if free(m):
            y, mo = int(m[2]), MONTHS[m[1]]
            pts.append((m.start(), date(y, mo, 1), _month_end(y, mo))); take(m)
    for m in re.finditer(rf"\b({months})\b", q):
        if not free(m) or (m[1] == "may" and not re.search(r"\b(in|during|of|for|since|until|to|from|and|between|early|late|mid)\s+may$", q[:m.end()])):
            continue
        if len(m[1]) <= 4 and m[1] not in ("may", "june", "july") and not re.search(r"\d", q[max(0, m.start() - 4): m.end() + 6]):
            continue                                       # "mar", "sep", "oct" alone are rarely months
        y, mo = note_year(default_year), MONTHS[m[1]]
        pts.append((m.start(), date(y, mo, 1), _month_end(y, mo))); take(m)
        months_borrowed.add(y)
    for m in re.finditer(r"\b(20[12]\d)\b", q):
        if free(m):
            y = int(m[1])
            if y in months_borrowed:
                take(m)                                # "February of year 2020": the year belongs to the month
                continue
            pts.append((m.start(), date(y, 1, 1), date(y, 12, 31))); take(m)
    # relative words: the data ends on 31 Dec 2022, so "last year" / "this year" can only mean 2022
    for m in re.finditer(r"\b(last|this|past|previous|the latest|most recent)\s+year\b", q):
        if free(m):
            pts.append((m.start(), date(2022, 1, 1), date(2022, 12, 31))); take(m)
            ex.notes.append(f'"{m[0]}" read as 2022, the last year in CovKG (data ends on 31 Dec 2022)')
    for m in re.finditer(r"\b(?:last|past)\s+(\d{1,2}|three|six|twelve)\s+months?\b", q):
        if free(m):
            k = {"three": 3, "six": 6, "twelve": 12}.get(m[1]) or int(m[1])
            y, mo = 2022, 12 - k + 1
            while mo < 1:
                y, mo = y - 1, mo + 12
            pts.append((m.start(), date(y, mo, 1), LAST)); take(m)
            ex.notes.append(f'"{m[0]}" counted back from the end of the data (31 Dec 2022)')
    pts.sort()
    if not pts:
        m = re.search(r"\b(?:the\s+)?(?:whole|entire|full)\s+(?:pandemic|period|time|data)\b|\ball time\b", q)
        if m:
            ex.start, ex.end = FIRST.isoformat(), LAST.isoformat()
            ex.explicit.add("time")
        return
    ex.explicit.add("time")
    if len(pts) >= 2 and re.search(r"\b(between|from|since)\b", q):
        start, end = pts[0][1], pts[1][2]
    elif re.search(r"\b(since|after|from)\b", q) and len(pts) == 1:
        start, end = pts[0][1], LAST
    elif re.search(r"\b(until|before|up to|till|through)\b", q) and len(pts) == 1:
        start, end = FIRST, pts[0][2]
    else:
        start, end = pts[0][1], pts[0][2]
        if len(pts) > 1 and not (re.search(r"\bcompare\b|\bvs\b|\bversus\b", q)):
            end = max(p[2] for p in pts)                   # "2020 and 2021" -> both years
    if start > end:
        start, end = end, start
    if end < FIRST or start > LAST:
        ex.notes.append(f"CovKG covers {FIRST} to {LAST}; the date asked is outside it")
    ex.start, ex.end = _clamp(start).isoformat(), _clamp(end).isoformat()
