"""The general mechanisms the competency queries needed, on the synthetic cube (offline, exact answers)."""
import pytest

from backend import query_builder as qb
from backend.query_builder import CubePlan, TimeSpec
from conftest import BAVARIA_WEATHER_CASES, DAYS, ENGINEER_CASES, ENGINEER_YEARLY_DEATHS, daily, thermal


@pytest.fixture
def cat(synthetic_catalog):
    return synthetic_catalog


@pytest.fixture
def store(synthetic):
    return synthetic[0]


@pytest.fixture
def bot(synthetic, synthetic_catalog):
    from backend.answer import Assistant
    return Assistant(synthetic[0], synthetic_catalog)


def run(cat, store, **kw):
    if isinstance(kw.get("time"), dict):
        kw["time"] = TimeSpec(**kw["time"])
    return qb.execute(CubePlan(**kw), store, cat)


# ---------- the catalog measures what the builder needs ----------

def test_catalog_knows_dynamics_grains_and_coverage(cat):
    assert cat.cuboid("weather")["attribute_dynamics"]["thermalSubtype"] == "changes"
    occ = cat.cuboid("occupation")
    assert occ["time_grains"]["coarser_only"] == {"year": 1}
    assert occ["coverage"]["Deaths"]["Italy"]["year_only"]["first"] == "2020"
    assert cat.cuboid("spatiotemporal")["coverage"]["Confirmed"]["Germany"]["first"] == "2020-01-01"


# ---------- running totals x an attribute that changes every day ----------

def test_running_total_split_by_a_daily_attribute(cat, store):
    r = run(cat, store, op="breakdown", cuboid="weather", group_by="thermalSubtype", filters={"country": ["Italy"]})
    warm = sum(2 * daily(i) for i in range(1, DAYS + 1) if thermal(i) == "Warm")
    cool = sum(2 * daily(i) for i in range(1, DAYS + 1) if thermal(i) == "Cool")
    assert dict(zip(r.df["group"], r.df["value"])) == {"Warm": warm, "Cool": cool}
    assert [p.semantics for p in r.parts] == ["cumulative_daily"]


def test_running_total_filtered_by_a_daily_attribute_in_a_window(cat, store):
    r = run(cat, store, op="rank", cuboid="weather", group_by="country", filters={"thermalSubtype": ["Warm"]},
            time={"start": "2020-01-05", "end": "2020-01-10"})
    assert r.df["value"].tolist() == [sum(2 * daily(i) for i in range(5, 11) if thermal(i) == "Warm")]


# ---------- overlapping levels and rows dated only by year ----------

def test_overlapping_levels_count_each_row_once(cat, store):
    r = run(cat, store, op="breakdown", cuboid="occupation", group_by="majorOccupation",
            time={"start": "2020-01-01", "end": "2020-01-31"})
    assert r.df["value"].tolist() == [sum(ENGINEER_CASES.values())]           # not 2x or 3x
    s = run(cat, store, op="breakdown", cuboid="occupation", group_by="submajorOccupation",
            time={"start": "2020-01-01", "end": "2020-01-31"})
    assert s.df["value"].tolist() == [sum(ENGINEER_CASES.values())]


def test_yearly_rows_count_for_a_whole_year_only(cat, store):
    year = run(cat, store, op="rank", cuboid="occupation", measure="Deaths", group_by="country", time={"start": "2020", "end": "2020"})
    assert dict(zip(year.df["group"], year.df["value"])) == {"Italy": ENGINEER_YEARLY_DEATHS}
    jan = run(cat, store, op="rank", cuboid="occupation", measure="Deaths", group_by="country",
              time={"start": "2020-01-01", "end": "2020-01-31"})
    assert jan.df.empty and any("per year only" in c for c in jan.caveats)


# ---------- the language side ----------

def test_a_word_naming_several_members(bot):
    a = bot.ask("How many cases among occupation Engineers in January 2020?", None)
    assert a.op == "total" and a.facts["total"] == sum(ENGINEER_CASES.values())
    assert any('"engineers" read as' in n for n in a.notes)


def test_a_condition_from_another_cuboid_is_matched_by_region_and_day(bot):
    # drill-across: Bavaria's engineer cases count only on days Bavaria's weather was Warm (days 1 and 3)
    a = bot.ask("How many cases among occupation Engineers in January 2020 at warm temperature?", None)
    warm = sum(c for i, c in ENGINEER_CASES.items() if thermal(i) == "Warm")
    assert a.text.startswith("**Combined with weather data:**") and a.facts["total"] == warm
    cool = bot.ask("How many cases among engineers in January 2020 on cool days?", None)
    assert cool.facts["total"] == sum(ENGINEER_CASES.values()) - warm
    assert any("SELECT DISTINCT ?region ?t_day" in q and "weatherDataset" in q for q in a.sparql)


def test_a_condition_that_cannot_be_matched_stops_the_question(bot):
    # occupation deaths are dated by YEAR only: they cannot be matched with daily weather. The question is
    # refused; it is never answered with the condition silently dropped (the yearly total stays askable).
    a = bot.ask("How many deaths among occupation Engineers in 2020 at warm temperature?", None)
    assert a.clarification and "per year" in a.text and not a.table and "total" not in a.facts
    b = bot.ask("How many deaths among occupation Engineers in 2020?", None)
    assert b.facts["total"] == ENGINEER_YEARLY_DEATHS


def test_a_monthly_cuboid_cannot_take_a_weather_condition(cat):
    assert qb.across_problem(cat, "comorbidity", "weather", "thermalSubtype").startswith(
        "the comorbidity data is recorded per month")
    assert qb.across_problem(cat, "occupation", "weather", "thermalSubtype") is None


def test_a_country_without_the_measure_is_said_not_summed(bot):
    # Germany's occupation rows hold cases only: "no deaths were recorded" would be wrong
    a = bot.ask("How many deaths among occupation Engineers in Germany in 2020?", None)
    assert a.clarification and "holds no deaths for Germany" in a.text
    assert "No deaths were recorded" not in a.text


def test_both_measures(bot):
    a = bot.ask("How many cases and deaths in Italy in January 2020?", None)
    assert a.facts["cases"]["total"] == 2 * sum(daily(i) for i in range(1, DAYS + 1))
    assert a.facts["deaths"]["total"] == DAYS // 2                        # Italy's deaths: a running total too
    assert {r["measure"] for r in a.table} == {"cases", "deaths"}


def test_both_measures_where_one_is_empty_says_so(bot):
    a = bot.ask("What kind of temperature has most confirmed and/or deaths in Roma on January 5, 2020?", None)
    assert a.facts["items"][0]["name"] == thermal(5)
    assert any("holds no deaths" in n for n in a.notes)


def test_two_members_of_one_level_are_compared(bot):
    a = bot.ask("Which has more cases: Good PM2.5 or Bad PM2.5?", None)
    assert a.op == "compare" and {i["name"] for i in a.facts["items"]} == {"Good PM2.5", "Bad PM2.5"}


def test_month_of_year_is_one_month(bot):
    a = bot.ask("How many deaths in place of death Homelike during month January of year 2020?", None)
    assert a.plans[0]["time"] == {"start": "2020-01-01", "end": "2020-01-31", "grain": None}
    assert a.facts["total"] == 12


def test_a_split_says_how_much_has_no_class(bot):
    a = bot.ask("Deaths by place of death type in Germany in January 2020", None)
    assert {i["name"]: i["value"] for i in a.facts["items"]} == {"Healthcare": 30, "Homelike": 12, "Other": 5}
    assert a.facts["not_classified"] == 4 and a.facts["total_including_unclassified"] == 51
    assert "4 of the 51 deaths" in a.text


def test_a_placeholder_member_is_not_a_finer_level(cat, store):
    """Rows carry EMPTY placeholders for levels that do not apply; the exclusive branches must ignore them."""
    r = run(cat, store, op="breakdown", cuboid="placeofdeath", measure="Deaths", group_by="deathPlaceType")
    assert sum(r.df["value"]) == 47                               # 30 + 12 + 5; the unclassified 4 are in no group


def test_a_split_by_the_other_cuboids_classes(bot):
    a = bot.ask("Cases among engineers in January 2020 by temperature", None)
    got = {r["name"]: r["value"] for r in a.table}
    assert got == {"Warm": sum(c for i, c in ENGINEER_CASES.items() if thermal(i) == "Warm"),
                   "Cool": sum(c for i, c in ENGINEER_CASES.items() if thermal(i) == "Cool")}


def test_coverage_summary_comes_from_the_catalog(cat):
    from backend.coverage import summary
    s = summary(cat)
    countries = {r["country"] for r in s["matrix"]}
    assert {"Germany", "Italy"} <= countries
    occ = [r for r in s["rows"] if r["key"] == "occupation" and r["country"] == "Germany"]
    assert occ and occ[0]["cases"] and not occ[0]["deaths"]
    weather = [c for c in s["combinations"] if c["data set"] == "Occupation" and c["condition from"] == "Weather"]
    assert weather and weather[0]["possible"]
