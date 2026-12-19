"""
Check the mirror against the paper (Deb Nath et al., CovKG, IJIMDI 5 (2025) 100325, Table 5).

The paper reports counts in millions with two decimals, so a count "matches" when it lies within
half of that rounding unit (+-0.005 M = +-5,000). Within 1 % it is "close" (a warning, e.g. the
paper may count triples slightly differently); beyond that it FAILS. Cuboids for which no
reference figure is recorded here are only required to be present and non-empty: no figure is
invented.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import config

# folder name -> observations in millions, as printed in the paper (only the ones we have).
TABLE5_OBSERVATIONS_M: dict[str, float | None] = {
    "spatioTemporalDataset": 2.32,
    "weatherDataset": 1.34,
    "urbanicityDataset": 1.57,
    "airPollutionDataset": None,
    "vaccineHesitancyDataset": None,
    "comorbidityDataset": None,
    "ethnicityDataset": None,
    "placeOfDeathDataset": None,
    "occupationDataset": None,
}
TABLE5_TRIPLES_M = 43.75
HALF_UNIT = 0.005e6
CLOSE = 0.01


@dataclass
class Result:
    item: str
    actual: int | None
    reference: float | None     # in absolute units, not millions
    verdict: str                # match | close | no-reference | missing | FAIL

    @property
    def ok(self) -> bool:
        return self.verdict in ("match", "close", "no-reference")

    def line(self) -> str:
        act = f"{self.actual:>12,}" if self.actual is not None else f"{'-':>12}"
        ref = f"{self.reference/1e6:6.2f} M" if self.reference else f"{'':>8}"
        return f"  {self.verdict:12} {self.item:26} {act}   paper {ref}"


def judge(actual: int | None, ref_m: float | None) -> str:
    if actual is None or actual == 0:
        return "missing"
    if ref_m is None:
        return "no-reference"
    diff = abs(actual - ref_m * 1e6)
    if diff <= HALF_UNIT:
        return "match"
    return "close" if diff <= CLOSE * ref_m * 1e6 else "FAIL"


def check(stats: dict, expected: dict[str, float | None] = TABLE5_OBSERVATIONS_M,
          triples_m: float | None = TABLE5_TRIPLES_M) -> list[Result]:
    graphs = stats.get("graphs", {})
    out = [Result("schema (cdw.ttl)", graphs.get(config.SCHEMA_GRAPH, {}).get("triples"), None,
                  judge(graphs.get(config.SCHEMA_GRAPH, {}).get("triples"), None))]
    for folder, ref in expected.items():
        n = graphs.get(config.graph_for_folder(folder), {}).get("observations")
        out.append(Result(folder, n, ref * 1e6 if ref else None, judge(n, ref)))
    total = stats.get("total_triples")
    out.append(Result("all triples", total, triples_m * 1e6 if triples_m else None, judge(total, triples_m)))
    return out


def report(results: list[Result]) -> bool:
    for r in results:
        print(r.line())
    bad = [r for r in results if not r.ok]
    print(f"\n  {'PASS' if not bad else 'FAIL'}: {len(results) - len(bad)} of {len(results)} checks ok")
    return not bad
