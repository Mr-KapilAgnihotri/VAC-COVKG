"""
Read access to the GENERATED catalog (data/catalog.json, made by python -m backend.schema_sync).

Nothing here describes the cube by hand: every answer comes from the generated file, so the
query builder and the NLU always agree with what the graph really contains.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .schema_sync import CATALOG_PATH, MEMBER_INDEX_PATH, rollup_path


class CatalogError(KeyError):
    pass


class Catalog:
    def __init__(self, data: dict, members: list[dict] | None = None):
        self.data = data
        self.members = members or []

    @classmethod
    def load(cls, path: Path = CATALOG_PATH, members_path: Path | None = MEMBER_INDEX_PATH) -> "Catalog":
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} missing: run python -m backend.schema_sync")
        members = None
        if members_path and Path(members_path).exists():
            members = json.loads(Path(members_path).read_text(encoding="utf-8"))["members"]
        return cls(json.loads(Path(path).read_text(encoding="utf-8")), members)

    # ---- structure
    @property
    def cuboids(self) -> dict[str, dict]:
        return self.data["cuboids"]

    def cuboid(self, key: str) -> dict:
        try:
            return self.cuboids[key]
        except KeyError:
            raise CatalogError(f"unknown cuboid {key!r}; known: {sorted(self.cuboids)}") from None

    def cuboids_with_data(self) -> list[str]:
        return sorted(k for k, c in self.cuboids.items() if c["has_data"])

    def level(self, name: str) -> dict:
        try:
            return self.data["levels"][name]
        except KeyError:
            raise CatalogError(f"unknown level {name!r}") from None

    def measure(self, name: str) -> dict:
        try:
            return self.data["measures"][name]
        except KeyError:
            raise CatalogError(f"unknown measure {name!r}") from None

    def rollup(self, start: str, target: str) -> list[str] | None:
        return rollup_path(self.data["levels"], start, target)

    def ancestors(self, level: str) -> list[str]:
        out, cur = [], self.level(level)
        while cur.get("parent"):
            out.append(cur["parent"]["level"])
            cur = self.level(cur["parent"]["level"])
        return out

    # ---- data facts
    def countries_with_data(self, cuboid: str) -> list[str]:
        return self.cuboid(cuboid).get("countries_with_data", [])

    def grain(self, cuboid: str, country: str) -> list[str]:
        """Geography levels at which `cuboid` has observations for `country` ([] = none)."""
        return self.cuboid(cuboid).get("countries", {}).get(country, [])

    def records(self, cuboid: str, level: str, country: str) -> bool:
        """Does `country` name members at `level` in `cuboid` (directly, or at a finer level that rolls up
        to it)? Slovakia's occupation rows name minor groups only. True when the catalog does not say."""
        C = self.cuboid(cuboid)
        grain = C.get("other_grain")
        if not grain:
            return True
        bases = [b for b in C.get("other_levels", []) if b == level or level in self.ancestors(b)]
        return any(grain.get(b, {}).get(country, 0) > 0 for b in bases)

    def recorded_levels(self, cuboid: str, country: str, dimension: str | None = None) -> list[str]:
        """The levels `country` names in `cuboid`, finest first (optionally of one dimension)."""
        C = self.cuboid(cuboid)
        out = [lv for lv, per in (C.get("other_grain") or {}).items()
               if per.get(country, 0) > 0 and (dimension is None or self.level(lv).get("dimension") == dimension)]
        return sorted(out, key=lambda lv: -len(self.ancestors(lv)))

    MAX_DEFAULT_GROUPS = 40

    def level_chain(self, cuboid: str, level: str) -> list[str]:
        """The hierarchy `level` belongs to inside `cuboid`, finest first: thermalType -> [thermalSubtype,
        thermalType]; minorOccupation -> [individualOccupation, minorOccupation, submajorOccupation, ...]."""
        C = self.cuboid(cuboid)
        for b in sorted(C.get("other_levels", []), key=lambda x: -len(self.ancestors(x))):
            chain = [b] + self.ancestors(b)
            if level in chain:
                return chain
        return [level]

    def default_level(self, cuboid: str, level: str, countries: list[str] | None = None) -> str:
        """The level a split "by <dimension>" uses unless the user names another one: the FINEST level of
        that hierarchy that every country asked records and that has at most MAX_DEFAULT_GROUPS members
        (US occupations: 436 individual titles -> the 11 major groups; comorbidity: the 21 subtypes)."""
        chain = self.level_chain(cuboid, level)
        cs = countries or self.countries_with_data(cuboid)
        usable = [lv for lv in chain if all(self.records(cuboid, lv, c) for c in cs)] or chain
        for lv in usable:
            if len(self.members_of(lv)) <= self.MAX_DEFAULT_GROUPS:
                return lv
        return usable[-1]

    # ---- data quality (mirror/audit.py; docs/DESIGN_V2.md §2.6)
    def quality(self, cuboid: str, measure: str, countries: list[str] | None = None) -> dict:
        """{'rule': single | max_is_total | contaminated, 'drop_values': bool, 'quarantine': bool} for a query on
        these countries. Before the audit has run, nothing is flagged."""
        dq = self.data.get("data_quality") or {}
        m = (dq.get("multiplicity", {}).get(cuboid) or {}).get(measure) or {}
        asked = set(countries) if countries else None
        touches = lambda cs: asked is None or bool(asked & set(cs))       # noqa: E731
        hit = touches(m.get("countries", []))
        rule = m.get("rule", "single")
        rt = (dq.get("running_totals", {}).get(cuboid) or {}).get(measure) or {}
        quarantined_rt = [c for c, e in rt.items() if e.get("quarantined")]
        return {"rule": rule if rule == "max_is_total" or hit else "single",
                "drop_values": rule == "contaminated" and hit and m.get("resolved", 0) > 0,
                "quarantine": (rule == "contaminated" and hit and m.get("quarantined", 0) > 0) or touches(quarantined_rt)}

    def quality_notes(self, cuboid: str, measure: str, countries: list[str], start: str, end: str) -> list[str]:
        """Caveats for an answer the data-quality rules touched (only where the asked window meets them)."""
        dq = self.data.get("data_quality") or {}
        out = []
        word = "deaths" if measure == "Deaths" else "cases"
        countries = [c for c in countries if c not in self.derived(cuboid, measure)]   # left out anyway, and said why
        m = (dq.get("multiplicity", {}).get(cuboid) or {}).get(measure) or {}
        if m.get("rule") == "max_is_total":
            out.append(f"each record holds the {word} of several age groups and of all ages together; the all-ages "
                       "figure (the largest) was used, never the sum")
        for c, e in (m.get("by_country") or {}).items():
            if c in countries and e["first"] <= end and e["last"] >= start:
                rec = lambda n: f"{n:,} record{'' if n == 1 else 's'}"          # noqa: E731
                txt = (f"{c}: {rec(e['resolved'])} between {e['first']} and {e['last']} also carried a value copied "
                       f"from the {m.get('source')} data, which was not counted")
                if e["quarantined"]:
                    txt += f"; {rec(e['quarantined'])} could not be told apart from it and {'was' if e['quarantined'] == 1 else 'were'} left out"
                out.append(txt)
        rt = (dq.get("running_totals", {}).get(cuboid) or {}).get(measure) or {}
        for c in countries:
            e = rt.get(c) or {}
            if not e.get("quarantined") or not (e["first"] <= end and e["last"] >= start):
                continue
            sb = e.get("start_garbled")
            if sb:
                out.append(f"{c}: the first days of its running totals ({sb['from']} to {sb['until']} in "
                           f"{sb['series']:,} of {sb['of']:,} regions) hold garbled values and were set aside, so its "
                           f"{word} are counted from the day after")
                continue
            out.append(f"{c}: {e['quarantined']:,} region-days where the running total of {word} falls (a reporting "
                       f"error or a later correction) were set aside, between {e['first']} and {e['last']}")
        return out

    def usable_from(self, cuboid: str, measure: str, country: str) -> str | None:
        """First usable day when the start of a country's series was set aside (US: 2020-04-09)."""
        dq = self.data.get("data_quality") or {}
        sb = (((dq.get("running_totals", {}).get(cuboid) or {}).get(measure) or {}).get(country) or {}).get("start_garbled")
        if not sb:
            return None
        import datetime as dt
        return (dt.date.fromisoformat(sb["until"]) + dt.timedelta(days=1)).isoformat()

    def derived(self, cuboid: str, measure: str) -> dict:
        """Countries whose series in this cuboid only repeats another data set's records: {country: entry}."""
        dq = self.data.get("data_quality") or {}
        return (dq.get("derived", {}).get(cuboid) or {}).get(measure) or {}

    def semantics(self, cuboid: str, measure: str, country: str) -> str:
        """'cumulative' | 'per_period' | 'mixed' | 'unknown' (and 'unknown' when never checked)."""
        sem = self.cuboid(cuboid).get("measure_semantics", {}).get(measure, {})
        return sem.get(country, {}).get("kind", "unknown")

    def semantics_summary(self, cuboid: str, measure: str) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for country, v in self.cuboid(cuboid).get("measure_semantics", {}).get(measure, {}).items():
            out.setdefault(v["kind"], []).append(country)
        return {k: sorted(v) for k, v in sorted(out.items())}

    # ---- members (for the entity linker)
    def members_of(self, level: str) -> list[dict]:
        return [m for m in self.members if m["level"] == level]

    @lru_cache(maxsize=None)
    def _by_iri(self) -> dict[str, dict]:
        return {m["iri"]: m for m in self.members}

    def member_path(self, iri: str) -> list[str]:
        """Names from the member up: ['Pisa (PI)', 'Tuscany', 'Italy', 'Europe']."""
        out, m = [], self._by_iri().get(iri)
        while m:
            out.append(m["name"])
            m = self._by_iri().get(m["parent"]) if m.get("parent") else None
        return out


@lru_cache(maxsize=1)
def get_catalog() -> Catalog:
    return Catalog.load()
