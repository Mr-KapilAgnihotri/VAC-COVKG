"""
The 13 competency queries of the CovKG paper (Deb Nath et al., IJIMDI 5 (2025) 100325, Table 8), asked in
plain English on the REAL mirror and checked against ORACLES: values computed here by independently
written SPARQL (and pandas), never by the chatbot's query builder.

    python -m pytest tests/test_competency.py -m realdata -q        (needs data/mirror + data/catalog.json)

Where the paper's example has no data in CovKG (occupation deaths in Romania), the test checks that the
chatbot says so, names what it could not apply, and never presents an empty answer as a fact.
"""
import os
import re

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_MIRROR = os.path.exists(os.path.join(ROOT, "data", "mirror", "CURRENT"))
pytestmark = [pytest.mark.realdata,
              pytest.mark.skipif(not HAVE_MIRROR, reason="needs the real mirror (python -m mirror.build)")]
G = lambda f: f"<https://bike-csecu.com/datasets/CovKG/graph/{f}>"  # noqa: E731


@pytest.fixture(scope="module")
def bot():
    from backend.answer import Assistant
    from store import make_store
    return Assistant(make_store(timeout=1800))


@pytest.fixture(scope="module")
def sparql(bot):
    def run(q, **types):
        return bot.store.select(q, types=types or None, timeout=1800).df
    return run


def num(text: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]


# Q1 -------------------------------------------------------------------------------------------------
def test_q1_district_with_most_cases_on_a_day_and_its_population(bot, sparql):
    oracle = sparql(f"""SELECT ?nm ?c WHERE {{ GRAPH {G('spatioTemporalDataset')} {{
        ?cty ca:countryName "Bangladesh" . ?a1 ca:inCountry ?cty . ?a2 ca:inAdm1 ?a1 ; ca:adm2Name ?nm .
        ?o cp:adm2 ?a2 ; cp:day ?d ; cp:Confirmed ?c . ?d ca:dayName "2021-01-01" }} }}
        ORDER BY DESC(xsd:decimal(?c)) LIMIT 1""", c="float")
    a = bot.ask("What is the name and population of the district with max confirmed cases on January 1, 2021 "
                "in Bangladesh?", None)
    top = a.facts["items"][0]
    assert top["name"] == oracle["nm"][0] == "Dhaka" and top["value"] == oracle["c"][0] == 265
    assert len(a.facts["items"]) == 1 and top["population"] == 14_734_701
    assert "Wikidata" in a.text and "Dhaka" in a.text


# Q2 -------------------------------------------------------------------------------------------------
def test_q2_paper_example_romania_is_refused_with_the_reasons(bot):
    a = bot.ask("What is the number of deaths among occupation Engineers in Romania in the year 2020 at hot temperature?",
                None)
    assert a.clarification and "Romania" in a.text
    assert "Slovakia" in a.text and "United States" in a.text           # what the data does cover
    assert "temperature" in a.text                                     # the condition it cannot apply is named


def test_q2_us_engineers_deaths_2020_with_temperature_not_applied(bot, sparql):
    oracle = sparql(f"""SELECT (SUM(xsd:decimal(?d)) AS ?deaths) WHERE {{ GRAPH {G('occupationDataset')} {{
        ?o cp:individualOccupation ?m ; cp:Deaths ?d ; cp:adm1 ?a1 ; cp:year ?y . FILTER(?d != "")
        ?y ca:yearName "2020" . ?m ca:individualOccupationName ?occ .
        FILTER(REGEX(?occ, "\\\\bEngineers\\\\b|^Engineering "))   # ISCO 2149 "Engineering Professionals n.e.c." too
        ?a1 ca:inCountry ?c . ?c ca:countryName "United States" }} }}""", deaths="float")
    a = bot.ask("What is the number of deaths among occupation Engineers in the United States in the year 2020 "
                "at hot temperature?", None)
    assert oracle["deaths"][0] > 0                       # the yearly total exists ...
    # ... but the hot-day condition cannot be applied to yearly deaths: refused, never answered without it
    assert a.clarification and "per year" in a.text and not a.table and "total" not in a.facts


# Q3 -------------------------------------------------------------------------------------------------
def test_q3_no_deaths_recorded_is_said_not_ranked(bot, sparql):
    oracle = sparql(f"""SELECT (SUM(IF(?d = "", 0, xsd:decimal(?d))) AS ?deaths) WHERE {{ GRAPH {G('comorbidityDataset')} {{
        ?o cp:month ?m ; cp:Deaths ?d . ?m ca:monthName "20-Feb" }} }}""", deaths="float")
    assert oracle["deaths"][0] == 0
    a = bot.ask("What disease comorbidity has the highest number of deaths during month February of year 2020?", None)
    assert "No deaths were recorded" in a.text


def test_q3_a_month_with_data(bot, sparql):
    # oracle in pandas: every value of every record; a record holds age groups AND the all-ages total, so its
    # largest value is the record's count (checked here: the largest is never below the sum of the others)
    rows = sparql(f"""SELECT ?o ?dis ?d WHERE {{ GRAPH {G('comorbidityDataset')} {{
        ?o cp:diseaseSubtype ?s ; cp:month ?m ; cp:Deaths ?d . FILTER(?d != "") ?m ca:monthName "20-Dec" .
        ?s ca:diseaseSubtypeName ?dis }} }}""")
    rows["d"] = pd.to_numeric(rows["d"])
    per = rows.groupby(["o", "dis"])["d"].agg(["max", "sum"]).reset_index()
    assert (per["max"] >= per["sum"] - per["max"]).all()
    by = per.groupby("dis")["max"].sum().sort_values(ascending=False)
    deaths = sparql(f"""SELECT ?o ?d WHERE {{ GRAPH {G('placeOfDeathDataset')} {{
        ?o cp:month ?m ; cp:Deaths ?d . FILTER(?d != "") ?m ca:monthName "20-Dec" }} }}""")
    all_deaths = float(pd.to_numeric(deaths.drop_duplicates("o")["d"]).sum())
    a = bot.ask("What disease comorbidity has the highest number of deaths during month December of year 2020?", None)
    top = a.facts["items"][0]
    assert (top["name"], top["value"]) == (by.index[0], float(by.iloc[0])) and top["value"] > 0
    assert a.facts["mentions"]["covid_deaths"] == all_deaths
    assert top["share_percent"] == round(by.iloc[0] / all_deaths * 100, 1) or \
        abs(top["share_percent"] - by.iloc[0] / all_deaths * 100) < 0.01
    assert "more than 100%" in a.text and a.chart_kind == "bar"


# Q4 -------------------------------------------------------------------------------------------------
def test_q4_urban_vs_rural_adds_up_to_the_us_total(bot):
    a = bot.ask("Which has more infections of Covid-19? Urban (metropolitan) or Rural (non-metropolitan)?", None)
    vals = {i["name"]: i["value"] for i in a.facts["items"]}
    assert set(vals) == {"Metropolitan", "Nonmetropolitan"} and vals["Metropolitan"] > vals["Nonmetropolitan"] > 0
    # 436 counties carry NO urbanicity class: the answer must say how much that is, and the classes plus
    # that remainder must equal the US total of the case cuboid (an independent cuboid, same counties)
    us = bot.ask("How many cases in the United States in total?", None)
    assert sum(vals.values()) + a.facts["not_classified"] == pytest.approx(us.facts["total"], rel=0.002)
    assert "no urbanicity class" in a.text


# Q5 -------------------------------------------------------------------------------------------------
def test_q5_strongest_hesitancy_as_a_share_of_respondents(bot, sparql):
    df = sparql(f"""SELECT ?cn ?score (SUM(xsd:decimal(?c)) AS ?v) WHERE {{ GRAPH {G('vaccineHesitancyDataset')} {{
        ?o cp:adm1 ?a1 ; cp:hesitancyScore ?h ; cp:Confirmed ?c . FILTER(?c != "") ?h ca:hesitancyScoreName ?score
        FILTER(CONTAINS(?score, "after one year")) ?a1 ca:inCountry ?ct . ?ct ca:countryName ?cn }} }} GROUP BY ?cn ?score""",
                v="float")
    df["strong"] = df["score"].str.replace(r"\s+", " ", regex=True).str.startswith("Strongly disagree")
    df["answered"] = ~df["score"].str.startswith("Did not respond")
    g = df[df["answered"]].groupby("cn").apply(lambda x: 100 * x.loc[x["strong"], "v"].sum() / x["v"].sum())
    g = g.round(1).sort_values(ascending=False)
    a = bot.ask("Which countries have the strongest vaccine hesitancy to vaccines available after one year?", None)
    got = {i["name"]: i["share_percent"] for i in a.facts["items"]}
    assert got == g.to_dict() and a.facts["items"][0]["name"] == g.index[0]


# Q6 -------------------------------------------------------------------------------------------------
def test_q6_deaths_in_homelike_environments(bot, sparql):
    # oracle in pandas: each row's NAMED type, or the type of its NAMED subtype; every row counted once
    rows = sparql(f"""SELECT ?o ?d ?tn ?sn ?stn WHERE {{ GRAPH {G('placeOfDeathDataset')} {{
        ?o cp:month ?m ; cp:Deaths ?d . ?m ca:monthName "21-Jan" .
        OPTIONAL {{ ?o cp:deathPlaceType ?t . ?t ca:deathPlaceTypeName ?tn }}
        OPTIONAL {{ ?o cp:deathPlaceSubtype ?st . ?st ca:deathPlaceSubtypeName ?sn . ?st ca:inDeathPlaceType ?pt .
                   ?pt ca:deathPlaceTypeName ?stn }} }} }}""")
    rows["type"] = rows["tn"].fillna(rows["stn"])
    rows["d"] = pd.to_numeric(rows["d"], errors="coerce").fillna(0)
    expected = float(rows.drop_duplicates("o").query("type == 'Homelike'")["d"].sum())
    a = bot.ask("How many deaths occurred in homelike environments in month January of year 2021?", None)
    assert a.op == "total" and a.facts["total"] == expected == 28_544
    assert "28,544" in a.text


# Q7-Q10 ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("word,expected", [("thermal weather", "Very Warm"), ("humidity", "Dry Air"),
                                           ("precipitation", "Without precipitation"), ("windspeed", "Weak Wind")])
def test_q7_q10_weather_kind_for_feni(bot, word, expected):
    a = bot.ask(f"What kind of {word} has most number of confirmed and/or death on January 1, 2021 in Feni, "
                "Chittagong, Bangladesh?", None)
    cases = a.facts.get("cases", a.facts)
    assert cases["items"][0]["name"] == expected and cases["items"][0]["value"] == 1
    # Bangladesh's weather rows hold no death values at all: that is said, not reported as "no deaths"
    assert "holds no deaths for Bangladesh" in a.text


# Q11 ------------------------------------------------------------------------------------------------
def test_q11_deaths_in_asia_on_hazardous_air_days_2020(bot, sparql):
    vals = sparql(f"""SELECT ?a1 ?dn (MAX(xsd:decimal(?d)) AS ?v) WHERE {{ GRAPH {G('airPollutionDataset')} {{
        ?ct ca:countryName "India" . ?a1 ca:inCountry ?ct . ?o cp:adm1 ?a1 ; cp:day ?day ; cp:Deaths ?d . FILTER(?d != "")
        ?day ca:dayName ?dn }} }} GROUP BY ?a1 ?dn""", v="float", dn="string")
    haz = sparql(f"""SELECT DISTINCT ?a1 ?dn WHERE {{ GRAPH {G('airPollutionDataset')} {{
        ?ct ca:countryName "India" . ?a1 ca:inCountry ?ct . ?o cp:adm1 ?a1 ; cp:day ?day ; cp:pollution ?p .
        ?p ca:pollutionName ?pn . FILTER(STRSTARTS(?pn, "Hazardous")) ?day ca:dayName ?dn .
        FILTER(?dn >= "2020-01-01" && ?dn <= "2020-12-31") }} }}""", dn="string")
    vals = vals.sort_values(["a1", "dn"])
    # India: running totals. Values that would make a total fall are set aside first (the audit rule R3, itself
    # tested on hand-made series in test_audit.py), then each day's new deaths are the step from the day before
    from mirror.audit import clean_running_total
    vals = vals[~vals.groupby("a1")["v"].transform(lambda s: pd.Series(clean_running_total(s.tolist()), index=s.index))]
    vals["new"] = vals.groupby("a1")["v"].diff().fillna(vals["v"])       # judged on the whole series, then cut
    assert (vals["new"] >= 0).all()
    vals = vals[vals["dn"] <= "2020-12-31"]
    expected = float(vals.merge(haz, on=["a1", "dn"])["new"].sum())
    a = bot.ask("How many patients died of Covid-19 in Asia in region of hazardous air pollution in 2020?", None)
    assert a.op == "total" and a.facts["total"] == pytest.approx(expected) and expected > 0
    assert a.facts["countries_with_data"] == ["India"] and "South Africa" not in a.text   # Asia only


# Q12 ------------------------------------------------------------------------------------------------
def test_q12_race_with_most_deaths_2021(bot, sparql):
    oracle = sparql(f"""SELECT ?race (SUM(IF(?d = "", 0, xsd:decimal(?d))) AS ?deaths) WHERE {{ GRAPH {G('ethnicityDataset')} {{
        ?o cp:race ?r ; cp:month ?m ; cp:Deaths ?d . ?m ca:monthName ?mn FILTER(STRSTARTS(?mn, "21-")) . ?r ca:raceName ?race }} }}
        GROUP BY ?race ORDER BY DESC(?deaths) LIMIT 1""", deaths="float")
    a = bot.ask("What race has the highest number of deaths in 2021?", None)
    top = a.facts["items"][0]
    assert (top["name"], top["value"]) == (oracle["race"][0], oracle["deaths"][0]) == ("White", 301_648)


# Q13 ------------------------------------------------------------------------------------------------
def test_q13_confirmed_cases_in_medical_professions(bot, sparql):
    # oracle in pandas: every row's NAMED occupation members (any level), walked up the hierarchy in Python
    rows = sparql(f"""SELECT ?o ?c ?m WHERE {{ GRAPH {G('occupationDataset')} {{ ?o cp:Confirmed ?c . FILTER(?c != "")
        {{ ?o cp:individualOccupation ?m . ?m ca:individualOccupationName ?x }} UNION
        {{ ?o cp:minorOccupation ?m . ?m ca:minorOccupationName ?x }} }} }}""", c="float")
    links = sparql(f"""SELECT ?child ?parent WHERE {{ GRAPH {G('occupationDataset')} {{
        {{ ?child ca:inMinorOcc ?parent }} UNION {{ ?child ca:inSubmajorOcc ?parent }} }} }}""")
    names = sparql(f"""SELECT ?s ?n WHERE {{ GRAPH {G('occupationDataset')} {{ ?s ca:submajorOccupationName ?n }} }}""")
    up = dict(zip(links["child"], links["parent"]))
    health = set(names[names["n"].isin(["Health Professionals", "Health Associate Professionals"])]["s"])

    def is_health(m):
        for _ in range(4):
            if m in health:
                return True
            m = up.get(m)
        return False
    rows["health"] = rows["m"].map(is_health)
    expected = float(rows[rows["health"]].drop_duplicates("o")["c"].sum())
    a = bot.ask("What is the total number of confirmed cases in medical professions?", None)
    assert a.op == "total" and a.facts["total"] == expected > 0


# never a silent omission ----------------------------------------------------------------------------
def test_a_condition_from_another_cuboid_is_always_named(bot):
    a = bot.ask("What is the number of deaths among occupation Engineers in Turkey in the year 2021 at hot temperature?",
                None)
    assert "temperature" in a.text.split("\n")[0] or "temperature" in (a.clarification or "")
    assert "No deaths were found for this selection" not in a.text


# combining data sets (drill-across by region and day) -------------------------------------------------
def _occ_by_class(sparql, country, level, names):
    """Independent oracle: occupation cases per weather class of the SAME region on the SAME day."""
    vals = " ".join(f'"{n}"' for n in names)
    df = sparql(f"""SELECT ?cls (SUM(xsd:decimal(?c)) AS ?cases) WHERE {{
      GRAPH {G('occupationDataset')} {{ ?o cp:{level} ?m ; cp:Confirmed ?c ; cp:adm1 ?r ; cp:day ?d . FILTER(?c != "")
         ?m ca:{level}Name ?mn . VALUES ?mn {{ {vals} }} ?r ca:inCountry ?k . ?k ca:countryName "{country}" }}
      OPTIONAL {{ GRAPH {G('weatherDataset')} {{ ?w cp:adm1 ?r ; cp:day ?d ; cp:thermalSubtype ?t .
                                               ?t ca:thermalSubtypeName ?cls }} }} }} GROUP BY ?cls""", cases="float")
    return {r["cls"]: r["cases"] for _, r in df.iterrows() if isinstance(r["cls"], str) and r["cases"] > 0}


def test_slovak_engineers_split_by_the_weather_of_their_region_and_day(bot, sparql):
    expected = _occ_by_class(sparql, "Slovakia", "minorOccupation",
                             ["Electrotechnology Engineers", "Engineering Professionals (excluding Electrotechnology)"])
    a = bot.ask("Cases among engineers in Slovakia by temperature", None)
    assert a.text.startswith("**Combined with weather data:**")
    got = {r["name"]: r["value"] for r in a.table if r["value"] > 0}
    assert got == expected and sum(got.values()) > 0


def test_turkish_professionals_on_hot_days(bot, sparql):
    expected = _occ_by_class(sparql, "Turkey", "majorOccupation", ["Professionals"])["Hot"]
    a = bot.ask("How many cases among professionals in Turkey on hot days?", None)
    assert a.facts["total"] == expected > 0


def test_no_hot_day_is_a_true_zero_and_says_where_the_cases_fell(bot):
    a = bot.ask("How many cases among engineers in Slovakia in 2020 at hot temperature?", None)
    assert "none on days matching" in a.text          # Kosice had no "Hot" day in the window: a real zero


def test_yearly_deaths_cannot_take_a_daily_condition(bot):
    a = bot.ask("What is the number of deaths among occupation Engineers in the United States in the year 2020 "
                "at hot temperature?", None)
    assert a.clarification and "per year" in a.text and not a.table


def test_as_well_is_not_a_county(bot):
    # the fuzzy matcher once read "as well" as Caswell County and refused with "cannot be split by adm2"
    a = bot.ask("What is the number of deaths among occupation Engineers in Romania in the year 2020 at hot "
                "temperature? tell in total as well", None)
    assert "adm2" not in a.text and "Caswell" not in a.text and "Romania" in a.text
