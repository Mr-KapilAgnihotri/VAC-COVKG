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
