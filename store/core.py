"""
The engine-independent part of the store: one term format, typed DataFrames, errors, normalisation.

Every backend (local mirror, remote endpoint) turns its answer into the same RawResult, so the
same query gives the same DataFrame whichever backend ran it. Why that matters: the remote
endpoint is a drop-in replacement, and the cache can store results without knowing their origin.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import pandas as pd

XSD = "http://www.w3.org/2001/XMLSchema#"
INTEGER_TYPES = {XSD + t for t in ("integer", "int", "long", "short", "byte", "nonNegativeInteger",
                                   "positiveInteger", "unsignedInt", "unsignedLong", "negativeInteger",
                                   "nonPositiveInteger", "unsignedShort", "unsignedByte")}
FLOAT_TYPES = {XSD + t for t in ("decimal", "double", "float")}
ISO_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class StoreError(Exception):
    """Any failure of the store."""


class QueryTimeout(StoreError):
    """The query ran longer than the allowed time."""


class QueryError(StoreError):
    """The query is malformed, refused, or the backend rejected it."""


@dataclass(frozen=True)
class Term:
    kind: str                     # "uri" | "literal" | "bnode"
    value: str
    datatype: str | None = None   # literals only
    lang: str | None = None


@dataclass
class RawResult:
    variables: list[str]
    rows: list[list[Term | None]]


@dataclass
class QueryResult:
    df: pd.DataFrame
    seconds: float                # time of the backend call (0 for a cache hit's own lookup)
    source: str                   # "mirror" | "remote"   (where the data came from)
    cached: bool = False
    query: str = ""
    meta: dict = field(default_factory=dict)


def _column(terms: list[Term | None], hint: str | None) -> pd.Series:
    vals = [t for t in terms if t is not None]
    raw = [t.value if t is not None else None for t in terms]
    kind = hint
    if kind is None and vals and all(t.kind == "literal" for t in vals):
        types = {t.datatype for t in vals}
        if types <= INTEGER_TYPES:
            kind = "int"
        elif types <= INTEGER_TYPES | FLOAT_TYPES:
            kind = "float"
        elif types == {XSD + "date"} or (types <= {XSD + "string", None} and all(ISO_DAY.match(t.value) for t in vals)):
            kind = "date"
        elif types <= {XSD + "dateTime"}:
            kind = "datetime"
        elif types == {XSD + "boolean"}:
            kind = "bool"
    if kind == "int":
        return pd.array([int(v) if v not in (None, "") else None for v in raw], dtype="Int64")
    if kind in ("float", "number"):
        return pd.array([float(v) if v not in (None, "") else None for v in raw], dtype="Float64")
    if kind in ("date", "datetime"):
        return pd.to_datetime(pd.Series(raw, dtype="object"), errors="coerce")
    if kind == "bool":
        return pd.array([None if v is None else v in ("true", "1") for v in raw], dtype="boolean")
    return pd.array(raw, dtype="string")


def to_frame(raw: RawResult, types: dict[str, str] | None = None) -> pd.DataFrame:
    """Typed DataFrame: numbers by XSD datatype, ISO days to datetime, everything else string.

    `types` forces a column: "int" | "float" | "number" | "date" | "datetime" | "bool" | "string".
    """
    types = types or {}
    cols = {v: _column([r[i] for r in raw.rows], types.get(v)) for i, v in enumerate(raw.variables)}
    df = pd.DataFrame(cols, columns=raw.variables)
    return df.reset_index(drop=True)


def normalise(query: str) -> str:
    """Collapse whitespace OUTSIDE string literals and <IRIs>, so layout changes hit the same cache key.

    Comments are NOT stripped: '#' also appears inside CovKG IRIs (ontology#Day#488) and literals.
    """
    out, i, n = [], 0, len(query)
    while i < n:
        c = query[i]
        if c in "\"'<":
            close = ">" if c == "<" else c
            j = i + 1
            while j < n and query[j] != close:
                j += 2 if query[j] == "\\" and close != ">" else 1
            if c == "<" and (j >= n or any(ch.isspace() for ch in query[i + 1:j])):
                out.append(c)              # a "<" comparison, not an IRI
                i += 1
                continue
            out.append(query[i:j + 1])
            i = j + 1
        elif c.isspace():
            while i < n and query[i].isspace():
                i += 1
            out.append(" ")
        else:
            out.append(c)
            i += 1
    return "".join(out).strip()


def query_key(query: str, backend_id: str) -> str:
    return hashlib.sha256((backend_id + "\n" + normalise(query)).encode("utf-8")).hexdigest()


_WRITE = re.compile(r"\b(INSERT|DELETE|LOAD|CLEAR|CREATE|DROP|COPY|MOVE|ADD)\b", re.I)
_FORM = re.compile(r"\b(SELECT|ASK|CONSTRUCT|DESCRIBE)\b", re.I)


def check_read_only(query: str) -> None:
    """Refuse SPARQL Update. Literals and IRIs are blanked first so 'DELETE' in a name is fine."""
    bare = re.sub(r'"[^"]*"|\'[^\']*\'|<[^>\s]*>', " ", query)
    if not _FORM.search(bare) or _WRITE.search(bare):
        raise QueryError("only read queries (SELECT / ASK) are allowed")
