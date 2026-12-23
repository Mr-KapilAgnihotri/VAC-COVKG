"""
GROUNDING: is every data value in an answer's text a computed fact, attached to the right name, from a known
source? Used twice (docs/DESIGN_V2.md §6, phase D.5):
  * by the narrator, on the LLM's prose: any problem -> the template text is used instead;
  * by backend/provenance.py, on the final text: a sentence whose data value has no source is withheld.

A DATA VALUE is a number that claims something about the data. Years, dates, "top 10", "three states",
"per 100,000", the 19 of COVID-19 and numbers inside member names ("Particulate Matter 2.5") are not:
they are never checked, so they never trip the rule.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

NUM = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
DATES = re.compile(rf"\b\d{{4}}-\d{{2}}(?:-\d{{2}})?\b|\b{_MON} \d{{1,2}}(?:st|nd|rd|th)?\b(?:,? \d{{4}}\b)?|"
                   rf"\b\d{{1,2}}(?:st|nd|rd|th)? {_MON}\b(?:,? \d{{4}}\b)?|\b\d{{1,2}}[./]\d{{1,2}}[./]\d{{4}}\b", re.I)
NAMES = re.compile(r"\b(?:covid|sars[\W_]cov|isco)\W?\d+", re.I)                    # any hyphen, incl. U+2011
COUNTS = re.compile(r"\b(?:top|bottom|first|last|per|every)\s+(?:the\s+)?\d[\d,]*", re.I)
UNIT = re.compile(r"^\W{0,2}(?:million|thousand|billion)?\s*(?:(?:new|more|confirmed|covid\S*|reported|recorded|total|"
                  r"survey|registered)\s+){0,3}(?:cases?|deaths?|infections?|respondents?|fatalit\w+|people|%|percent)",
                  re.I)
VALUE_OF = re.compile(r"\b(?:value|total|count|figure|number|sum|with|at)\s+(?:of\s+)?(?:just |only |about )?$", re.I)
# facts that describe the answer's shape, not the data
SHAPE = {"groups_shown", "periods", "population_year", "level", "window", "status", "usable_from"}
SMALL = 12                     # "3 districts", "the other 9 groups": counts of things shown


@dataclass
class Fact:
    value: float
    path: str                  # "items.Germany.share_percent"
    owner: str | None = None   # the place or category the value belongs to
    sources: tuple = field(default_factory=tuple)


def fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def facts_index(facts: dict, source_of=None) -> list[Fact]:
    """Every numeric fact with its owner. source_of(key, path) -> source ids (provenance fills it in)."""
    out: list[Fact] = []

    def walk(o, path, owner, key):
        if isinstance(o, dict):
            own = o["name"] if isinstance(o.get("name"), str) else o["series"] if isinstance(o.get("series"), str) else owner
            for k, v in o.items():
                if k not in SHAPE:
                    walk(v, path + [k], own, k)
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                name = v.get("name") if isinstance(v, dict) else None
                walk(v, path + [str(name if name is not None else i)], owner, key)
        elif isinstance(o, (int, float)) and not isinstance(o, bool) and o == o:
            p = ".".join(path)
            out.append(Fact(abs(float(o)), p, owner, tuple(source_of(key, p)) if source_of else ()))
        elif isinstance(o, str) and "caveats" in path:
            # a caveat is written by code from computed values: its numbers are facts too, its dates are not
            p = ".".join(path)
            clean = NAMES.sub(" ", DATES.sub(" ", o))
            for m in NUM.finditer(clean):
                if not _is_year(m.group()):
                    out.append(Fact(abs(float(m.group().replace(",", ""))), p, None,
                                    tuple(source_of("caveats", p)) if source_of else ()))
    walk(facts, [], None, "")
    return out


def _is_year(raw: str) -> bool:
    return bool(re.fullmatch(r"(?:19|20)\d\d", raw))


def _mask(text: str, names=()) -> str:
    """The text with every number that is not a data value blanked out, positions unchanged."""
    blank = lambda m: "\0" * len(m.group())                                              # noqa: E731
    t = text
    for n in sorted({n for n in names if re.search(r"\d", str(n))}, key=len, reverse=True):
        t = re.sub(re.escape(str(n)), blank, t, flags=re.I)
    for pat in (NAMES, DATES, COUNTS):
        t = pat.sub(blank, t)
    return t


def data_values(text: str, names=(), known_years=()) -> list[tuple[re.Match, float, float]]:
    """[(match, value, tolerance)] for each data value in `text`. The tolerance is half of the last digit
    written: "46.1%" may stand for 46.12, "44,700" for 44,694, "1.7 million" for 1,684,321."""
    masked = _mask(text, names)
    out = []
    for m in NUM.finditer(masked):
        raw, after = m.group(), masked[m.end():m.end() + 60]
        v = abs(float(raw.replace(",", "")))
        unit = bool(UNIT.match(after))
        # "with a value of 1." states a value without naming its unit; "at 3 places" does not
        stated = unit or (bool(VALUE_OF.search(masked[max(0, m.start() - 24):m.start()])) and not re.match(r"\s*[a-z]", after))
        if _is_year(raw) and (not unit or raw in known_years):
            continue
        if v <= SMALL and v == int(v) and not stated:
            continue
        if v == 100 and re.match(r"\s*(%|percent)", after):
            continue                                           # "add up to more than 100%"
        a = after.lstrip().lower()
        scale = 1e6 if a.startswith(("million", "m ")) else 1e3 if a.startswith(("thousand", "k ")) else 1
        if "." in raw:
            half, cap = 0.5 * 10 ** -len(raw.split(".")[1]), 1.0
        else:
            digits = raw.replace(",", "").lstrip("-")
            zeros = len(digits) - len(digits.rstrip("0")) if len(digits) > 2 else 0
            half, cap = 0.5 * 10 ** zeros, 0.01 if zeros else 1.0
        if scale > 1:
            cap = 0.03
        v *= scale
        out.append((m, v, max(min(half * scale, cap * v), 0.0) + 1e-6 * max(1.0, v)))
    return out


def _names(index: list[Fact]) -> list[str]:
    return list(dict.fromkeys(f.owner for f in index if f.owner))


def _question_numbers(extra: str) -> list[float]:
    clean = NAMES.sub(" ", DATES.sub(" ", extra or ""))
    return [abs(float(m.group().replace(",", ""))) for m in NUM.finditer(clean) if not _is_year(m.group())]


def trace(text: str, index: list[Fact], extra: str = "") -> tuple[list[dict], list[str]]:
    """(traced, unsourced): for each data value the facts it can be; values that match no fact.
    `extra` = the question and chart title: a number the user wrote may be repeated."""
    years = set(re.findall(r"\b(?:19|20)\d\d\b", extra or ""))
    asked = _question_numbers(extra)
    traced, bad = [], []
    for m, v, tol in data_values(text, _names(index), years):
        hits = [f for f in index if abs(f.value - v) <= tol]
        if hits:
            traced.append({"raw": m.group(), "start": m.start(), "end": m.end(), "facts": hits})
        elif not any(abs(v - q) <= tol for q in asked):
            bad.append(m.group())
    return traced, bad


SENTENCE = re.compile(r"(?<=[.!?])(?=\s+[A-Z\"*(])|(?=\n)")


def sentences(text: str) -> list[str]:
    """The text cut into sentences; joining them gives the text back."""
    return [s for s in SENTENCE.split(text) if s]


def swapped_values(text: str, index: list[Fact]) -> list[str]:
    """Values attached to the wrong name ("Texas 30k, California 45k" when it is the other way round).
    In each sentence the (name, value) pairs must fit the facts under ONE reading: the name before the
    value, the name after it, or both lists in order ("A and B with 1 and 2"). A sentence that fits none
    is reported; a sentence naming no item, or values that belong to every name, is not judged."""
    names = _names(index)
    if len(names) < 2:
        return []
    bad = []
    for s in sentences(text):
        low, spots, used = fold(s), [], [False] * (len(fold(s)) + 1)
        if len(low) != len(s):
            low = s.lower()
        for n in sorted(names, key=len, reverse=True):
            for m in re.finditer(rf"(?<!\w){re.escape(fold(n))}(?!\w)", low):
                if not any(used[m.start():m.end()]):
                    used[m.start():m.end()] = [True] * (m.end() - m.start())
                    spots.append((m.start(), n))
        spots.sort()
        if not spots:
            continue
        vals = []
        for t in trace(s, index)[0]:
            owners = {f.owner for f in t["facts"]}
            if None not in owners and not owners >= set(names):
                vals.append((t["start"], t["raw"], owners))
        if not vals:
            continue
        before = all((lambda c: c and c[-1] in o)([n for p, n in spots if p < at]) for at, _, o in vals)
        after = all((lambda c: c and c[0] in o)([n for p, n in spots if p > at]) for at, _, o in vals)
        order = len(vals) == len(spots) and all(n in o for (_, n), (_, _, o) in zip(spots, vals))
        if not (before or after or order):
            bad += [raw for _, raw, _ in vals]
    return bad


def tidy_numbers(text: str) -> str:
    """'44694.0' -> '44,694', '9723606' -> '9,723,606' (the LLM copies raw floats from the facts)."""
    text = re.sub(r"(?<![\w.,])(\d+)\.0(?![\d%]|\s*percent)", lambda m: f"{int(m[1]):,}", text)
    return re.sub(r"(?<![\w.,#/-])(\d{5,})(?![\w,/-]|\.\d)", lambda m: f"{int(m[1]):,}", text)


def with_markers(text: str, index: list[Fact], extra: str = "") -> str:
    """Reference markers at the end of each sentence that states data values: "... of 96,908 deaths [1] [2]."
    They follow from the facts each value matched, never from the LLM."""
    out = []
    for s in sentences(text):
        ids = set()
        for t in trace(s, index, extra)[0]:
            # the fact named in this sentence wins; a value shared by several facts takes the first
            named = [f for f in t["facts"] if f.owner and fold(f.owner) in fold(s)]
            ids |= set((named or t["facts"])[0].sources)
        if ids:
            body = s.rstrip()
            tail = re.search(r"[.!?]?(?:\*\*)?$", body).start()
            s = body[:tail] + "".join(f" [{i}]" for i in sorted(ids)) + body[tail:] + s[len(body):]
        out.append(s)
    return "".join(out)
