"""Phase 4: CubePlan -> SPARQL -> pandas, on the synthetic cube (Italy = running total, Germany = daily)."""
import re

import pytest

from backend import query_builder as qb
from backend.query_builder import CubePlan, PlanError, TimeSpec
from conftest import DAYS, daily, hesitancy


def S(a=1, b=DAYS):
    """Germany's new cases on days a..b; Italy's are exactly twice that."""
    return sum(daily(i) for i in range(a, b + 1))


def run(cat, store, **kw):
    if "time" in kw and isinstance(kw["time"], dict):
        kw["time"] = TimeSpec(**kw["time"])
    return qb.execute(CubePlan(**kw), store, cat)


@pytest.fixture
def cat(synthetic_catalog):
    return synthetic_catalog


@pytest.fixture
def store(synthetic):
    return synthetic[0]


# ---------- the core idea: new cases in the window, whatever the source format ----------

def test_rank_countries_does_not_sum_a_running_total(cat, store):
    r = run(cat, store, op="rank", group_by="country")
    got = dict(zip(r.df["group"], r.df["value"]))
    assert got == {"Italy": 2 * S(), "Germany": S()}          # a plain SUM would give Italy far more
    assert r.df["group"].tolist() == ["Italy", "Germany"]
    assert r.semantics == {"Germany": "per_period", "Italy": "cumulative"}
    assert sorted(p.semantics for p in r.parts) == ["cumulative", "per_period"]


def test_rank_in_a_window(cat, store):
    r = run(cat, store, op="rank", group_by="country", time={"start": "2020-01-05", "end": "2020-01-10"})
    assert dict(zip(r.df["group"], r.df["value"])) == {"Italy": 2 * S(5, 10), "Germany": S(5, 10)}


def test_trend_daily_new_cases_from_a_running_total(cat, store):
    r = run(cat, store, op="trend", filters={"country": ["Italy"]},
            time={"start": "2020-01-03", "end": "2020-01-06", "grain": "day"})
    assert r.df["period"].tolist() == ["2020-01-03", "2020-01-04", "2020-01-05", "2020-01-06"]
    assert r.df["value"].tolist() == [2 * daily(i) for i in range(3, 7)]   # day 3 is diffed against day 2


def test_trend_one_line_per_country(cat, store):
    r = run(cat, store, op="trend", series_by="country", time={"grain": "day"})
    for country, factor in (("Germany", 1), ("Italy", 2)):
        line = r.df[r.df["series"] == country]
        assert line["value"].tolist() == [factor * daily(i) for i in range(1, DAYS + 1)]


def test_trend_by_month(cat, store):
    r = run(cat, store, op="trend", series_by="country", time={"grain": "month"})
    assert set(r.df["bucket"]) == {"20-Jan"} and r.df["period"].tolist() == ["2020-01", "2020-01"]
    assert dict(zip(r.df["series"], r.df["value"])) == {"Germany": S(), "Italy": 2 * S()}


def test_share_and_compare(cat, store):
    r = run(cat, store, op="share", group_by="country")
    assert dict(zip(r.df["group"], r.df["share"])) == {"Italy": 66.67, "Germany": 33.33}
    c = run(cat, store, op="compare", group_by="country", filters={"country": ["Germany", "Italy"]})
    assert set(c.df["group"]) == {"Germany", "Italy"}


def test_regions_at_both_grains(cat, store):
    r = run(cat, store, op="rank", group_by="adm1")
    assert dict(zip(r.df["group"], r.df["value"])) == {"Lazio": 2 * S(), "Bavaria": S()}   # Roma rolls up to Lazio


def test_finer_than_recorded_is_left_out_with_a_caveat(cat, store):
    r = run(cat, store, op="rank", group_by="adm2")
    assert r.df["group"].tolist() == ["Roma"]
    assert any("Germany" in c and "coarser" in c for c in r.caveats)


def test_region_filter_narrows_to_its_country(cat, store):
    r = run(cat, store, op="rank", group_by="adm1", filters={"adm1": ["Lazio"]})
    assert r.df["group"].tolist() == ["Lazio"]
    assert [p.countries for p in r.parts] == [["Italy"]]


def test_filter_by_member_iri(cat, store):
    r = run(cat, store, op="rank", group_by="adm2",
            filters={"adm2": ["http://bike-csecu.com/datasets/covid/cdw/ontology#ADM2#70"]})
    assert r.df["group"].tolist() == ["Roma"] and r.df["value"].tolist() == [2 * S()]


def test_breakdown_by_a_non_geographic_dimension(cat, store):
    r = run(cat, store, op="breakdown", cuboid="vaccinehesitancy", group_by="hesitancyScore")
    low = sum(hesitancy(i, "Low") for i in range(1, DAYS + 1))
    assert dict(zip(r.df["group"], r.df["value"])) == {"High": 2 * low, "Low": low}
    assert dict(zip(r.df["group"], r.df["share"])) == {"High": 66.67, "Low": 33.33}


def test_unclassified_series_are_assumed_per_period_and_said_so(cat, store):
    r = run(cat, store, op="rank", cuboid="occupation", group_by="country")     # 3 values: too few to classify
    assert any("Germany" in c and "daily counts" in c for c in r.caveats)


def test_a_country_without_values_for_the_measure_is_left_out_and_said(cat, store):
    r = run(cat, store, op="rank", group_by="country", measure="Deaths")
    assert dict(zip(r.df["group"], r.df["value"])) == {"Italy": DAYS // 2}      # Germany's deaths are all ""
    assert any("Germany" in c and "holds no deaths" in c for c in r.caveats)


def test_a_country_that_does_not_record_the_level_is_left_out_and_said(cat, store):
    import copy
    cat2 = copy.deepcopy(cat)
    cat2.cuboid("occupation")["other_grain"]["individualOccupation"].pop("Germany")   # like Slovakia: groups only
    with pytest.raises(PlanError, match="Germany does not record individual occupations"):
        run(cat2, store, op="rank", cuboid="occupation", group_by="country",
            filters={"individualOccupation": ["Civil Engineers"], "country": ["Germany"]})
    assert cat2.records("occupation", "minorOccupation", "Germany")
    assert not cat2.records("occupation", "individualOccupation", "Germany")


def test_top_n_and_ascending(cat, store):
    r = run(cat, store, op="rank", group_by="country", order="asc", top_n=1)
    assert r.df["group"].tolist() == ["Germany"]


def test_a_second_run_is_served_from_the_cache(cat, tmp_path, synthetic):
    from store import Store
    from store.cache import ResultCache
    s = Store(synthetic[0].engine, ResultCache(tmp_path / "c.sqlite"))
    first = run(cat, s, op="rank", group_by="country")
    second = run(cat, s, op="rank", group_by="country")
    assert not first.cached and second.cached
    assert first.df.equals(second.df)


# ---------- the SPARQL it writes ----------

def test_every_query_stays_in_one_cuboid_graph(cat):
    plan = qb.validate(CubePlan(op="rank", group_by="country"), cat)
    parts, _, _ = qb.build(plan, cat)
    for p in parts:
        graphs = set(re.findall(r"GRAPH <([^>]+)>", p.sparql))
        assert graphs == {"https://bike-csecu.com/datasets/CovKG/graph/spatioTemporalDataset"}
        assert "VALUES ?country" in p.sparql and 'FILTER(?raw != "")' in p.sparql
        assert " UNION " in p.sparql                               # one branch per grain
    cum = next(p for p in parts if p.semantics == "cumulative")
    assert "MAX(?stamp) AS ?sL" in cum.sparql and "STRAFTER(?sP" in cum.sparql
    per = next(p for p in parts if p.semantics == "per_period")
    assert "MAX(" not in per.sparql


def test_names_are_escaped(cat):
    plan = qb.validate(CubePlan(op="rank", group_by="adm1", filters={"adm1": ['Bad"Name']}), cat)
    parts, _, _ = qb.build(plan, cat)
    assert '"Bad\\"Name"' in parts[0].sparql


@pytest.mark.parametrize("start,end,lower,expected", [
    ("2020-11-15", "2021-02-01", True, ["20-Nov", "20-Dec", "21-Jan", "21-Feb"]),
])
def test_month_names(start, end, lower, expected):
    assert qb._month_names(start, end) == expected


def test_before_window_conditions():
    assert qb._before("day", "2020-03-01") == '?tn < "2020-03-01"'
    assert qb._before("month", "2020-01-01") == "false"
    assert qb._before("month", "2020-03-01") == '?tn IN ("20-Jan", "20-Feb")'
    assert qb._before("year", "2021-06-01") == '?tn IN ("2020")'


@pytest.mark.parametrize("s,end,iso", [("2021", False, "2021-01-01"), ("2021", True, "2021-12-31"),
                                       ("2021-02", True, "2021-02-28"), ("2020-02", True, "2020-02-29"),
                                       ("2021-03-15", False, "2021-03-15")])
def test_dates_are_normalised(s, end, iso):
    assert qb._norm_day(s, end) == iso


# ---------- validation: readable refusals ----------

@pytest.mark.parametrize("kw,msg", [
    ({"op": "forecast"}, "unknown operation"),
    ({"op": "rank", "group_by": "country", "cuboid": "covid"}, "unknown cuboid"),
    ({"op": "rank", "group_by": "country", "cuboid": "climate"}, "no data"),
    ({"op": "rank", "group_by": "country", "cuboid": "vaccinehesitancy", "measure": "Deaths"}, "empty"),
    ({"op": "rank"}, "needs group_by"),
    ({"op": "rank", "group_by": "race"}, "not a dimension"),
    ({"op": "rank", "group_by": "day"}, "trend"),
    ({"op": "breakdown", "group_by": "country"}, "non-geographic"),
    ({"op": "compare", "group_by": "country", "filters": {"country": ["Italy"]}}, "two or more"),
    ({"op": "rank", "group_by": "country", "agg": "avg"}, "not supported"),
    ({"op": "rank", "group_by": "country", "top_n": 0}, "top_n"),
    ({"op": "rank", "group_by": "country", "time": {"start": "2021-05", "end": "2021-01"}}, "reversed"),
    ({"op": "rank", "group_by": "country", "time": {"start": "2019", "end": "2019"}}, "covers"),
    ({"op": "rank", "group_by": "country", "time": {"start": "last week"}}, "not a date"),
    ({"op": "trend", "time": {"grain": "week"}}, "grain"),
])
def test_validation(cat, kw, msg):
    if "time" in kw:
        kw["time"] = TimeSpec(**kw["time"])
    with pytest.raises(PlanError, match=msg):
        qb.validate(CubePlan(**kw), cat)


def test_unknown_country_gives_a_caveat_or_an_error(cat, store):
    r = run(cat, store, op="rank", group_by="country", filters={"country": ["Italy", "Atlantis"]})
    assert r.df["group"].tolist() == ["Italy"] and any("Atlantis" in c for c in r.caveats)
    with pytest.raises(PlanError, match="no country"):
        run(cat, store, op="rank", group_by="country", filters={"country": ["Atlantis"]})


def test_plan_round_trips_through_a_dict():
    p = CubePlan(op="trend", series_by="country", time=TimeSpec("2020-01", "2020-03", "month"))
    assert CubePlan.from_dict(p.to_dict()) == p


def test_trend_by_year(cat, store):
    r = run(cat, store, op="trend", time={"grain": "year"})
    assert r.df["bucket"].tolist() == ["2020"] and r.df["value"].tolist() == [3 * S()]


# ---------- value layouts: single, split, replicated ----------

def test_layouts_are_measured(cat):
    assert cat.cuboid("spatiotemporal")["value_layout"]["layout"] == "single"
    assert cat.cuboid("vaccinehesitancy")["value_layout"]["layout"] == "split"
    assert cat.cuboid("airpollution")["value_layout"]["layout"] == "replicated"


def test_replicated_copies_are_counted_once(cat, store):
    r = run(cat, store, op="rank", cuboid="airpollution", group_by="country")
    assert r.df["value"].tolist() == [S()]                     # not 2 x S (two pollutants carry a copy)
    t = run(cat, store, op="trend", cuboid="airpollution", time={"grain": "day"})
    assert t.df["value"].tolist() == [daily(i) for i in range(1, DAYS + 1)]


def test_replicated_breakdown_within_one_pollutant_has_shares(cat, store):
    from conftest import pm25_band
    r = run(cat, store, op="breakdown", cuboid="airpollution", group_by="pollution",
            filters={"pollutant": ["PM2.5"]})
    good = sum(daily(i) for i in range(1, DAYS + 1) if pm25_band(i) == "Good")
    assert dict(zip(r.df["group"], r.df["value"])) == {"Good PM2.5": good, "Bad PM2.5": S() - good}
    assert r.df["share"].sum() == pytest.approx(100, abs=0.02) and not r.caveats


def test_replicated_breakdown_across_pollutants_withholds_shares(cat, store):
    r = run(cat, store, op="breakdown", cuboid="airpollution", group_by="pollution")
    assert len(r.df) == 4 and r.df["value"].sum() == 2 * S()  # each day counted once per pollutant
    assert r.df["share"].isna().all()
    assert any("pick one pollutant" in c for c in r.caveats)


def test_a_garbled_spike_in_a_running_total_is_ignored(tmp_path):
    """US county series are garbled early on (Los Angeles: 193,576 cases on 2020-01-22). The value on
    the LAST day counts, not the maximum."""
    from backend import schema_sync as ss
    from backend.catalog import Catalog
    from conftest import synthetic_dumps
    from mirror import load
    from store import Store
    from store.local import LocalEngine
    stats = load.load(synthetic_dumps(tmp_path, spike_day=15), tmp_path / "m", quiet=True)
    store = Store(LocalEngine(tmp_path / "m"))
    data, index = ss.sync(store, stats, log=lambda *a: None)
    cat = Catalog(data, index["members"])
    assert cat.semantics("spatiotemporal", "Confirmed", "Italy") == "cumulative"
    r = run(cat, store, op="rank", group_by="country", filters={"country": ["Italy"]})
    assert r.df["value"].tolist() == [2 * S()]                  # MAX would have returned the spike
    w = run(cat, store, op="rank", group_by="country", filters={"country": ["Italy"]},
            time={"start": "2020-01-05", "end": "2020-01-10"})
    assert w.df["value"].tolist() == [2 * S(5, 10)]


def test_mixed_grain_in_a_non_geographic_dimension(cat, store):
    """Place of death: deaths recorded by subtype (Inpatient -> Healthcare, Nursing home -> Homelike) or
    only by type (Other). Grouping by type must count both; the direct branch alone missed 98 % of US deaths."""
    r = run(cat, store, op="breakdown", cuboid="placeofdeath", measure="Deaths", group_by="deathPlaceType")
    assert dict(zip(r.df["group"], r.df["value"])) == {"Healthcare": 30, "Homelike": 12, "Other": 5}
    s = run(cat, store, op="breakdown", cuboid="placeofdeath", measure="Deaths", group_by="deathPlaceSubtype")
    assert dict(zip(s.df["group"], s.df["value"])) == {"Inpatient": 30, "Nursing home": 12}
