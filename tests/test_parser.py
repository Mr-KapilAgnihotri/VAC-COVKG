"""Phase D parser (backend/parser.py): the schema stays within the structured-output limits, and a plan that
cannot be applied as asked is REFUSED, never run without its filter. Offline: plans are written by hand and
resolved against the real catalog (data/catalog.json); no LLM is called."""
import json

import pytest

from backend import parser
from backend.catalog import Catalog
from backend.entities import EntityLinker
from backend.nlu import finalize


@pytest.fixture(scope="module")
def cat():
    return Catalog.load()


@pytest.fixture(scope="module")
def linker(cat):
    return EntityLinker(cat)


def plan(**kw) -> dict:
    base = {"intent": "total", "followup_mode": "new", "datasets": ["spatiotemporal"], "measure": "unspecified",
            "places": [], "members": [], "unmatched_terms": [], "start": "", "end": "", "grain": "auto",
            "group_by": "none", "top_n": 0, "order": "desc", "per_100k": False, "output_hint": "auto", "why": False,
            "sum_overlapping": False, "include_population": False, "level_choice": "default"}
    base.update(kw)
    return base


def run(js, cat, linker, question=None, last=None):
    assert parser._well_formed(js, cat)
    return parser.resolve(js, question or "question about " + ", ".join(js["places"]), cat, linker, last)


# ---------------------------------------------------------------- schema
def test_schema_has_no_optional_or_union_fields(cat):
    s = parser.plan_schema(cat)
    assert s["additionalProperties"] is False and set(s["required"]) == set(s["properties"])
    text = json.dumps(s)
    assert "anyOf" not in text and "oneOf" not in text and '"null"' not in text
    assert all(not isinstance(v["type"], list) for v in s["properties"].values())
    for banned in ("minimum", "maximum", "minLength", "maxLength", "maxItems"):
        assert banned not in text


def test_schema_and_prompt_are_stable_for_caching(cat):
    assert parser.plan_schema(cat) == parser.plan_schema(cat)
    assert parser.system_prompt(cat) == parser.system_prompt(cat)       # identical bytes = cache hits
    assert "Nursing and Midwifery Professionals" in parser.system_prompt(cat)             # members to choose from are listed


def test_badly_shaped_replies_are_rejected(cat):
    assert not parser._well_formed(plan(intent="dance"), cat)
    assert not parser._well_formed(plan(top_n="5"), cat)
    assert not parser._well_formed(plan(start="March 2020"), cat)
    js = plan()
    del js["why"]
    assert not parser._well_formed(js, cat)


# ---------------------------------------------------------------- no silent drops
def test_nurse_cases_in_us_and_turkey_are_refused(cat, linker):
    # the Phase A failure: "registered nurses" was dropped and all 19 million US cases were reported.
    # CovKG's nearest member is the minor group below; US occupation rows hold deaths only.
    _, _, refusal = run(plan(intent="compare", datasets=["occupation"], measure="Confirmed",
                             places=["United States", "Turkey"], members=["Nursing and Midwifery Professionals"],
                             start="2020-01-01", end="2020-12-31"), cat, linker)
    assert refusal and "deaths only" in refusal["text"]


def test_turkey_names_major_groups_only(cat, linker):
    _, _, refusal = run(plan(datasets=["occupation"], measure="Confirmed", places=["Turkey"],
                             members=["Nursing and Midwifery Professionals"]), cat, linker)
    assert refusal and "major" in refusal["text"]


def test_unmatched_terms_and_unknown_members_are_refused(cat, linker):
    _, _, r1 = run(plan(places=["Greece"], unmatched_terms=["vaccinated pensioners"]), cat, linker)
    _, _, r2 = run(plan(places=["Greece"], members=["Pensioners"]), cat, linker)
    _, _, r3 = run(plan(places=["Atlantis"]), cat, linker)
    for r in (r1, r2, r3):
        assert r and "could not match" in r["text"] and r["facts"]["status"] == "not_understood"


def test_us_hot_days_are_refused(cat, linker):
    _, _, refusal = run(plan(datasets=["spatiotemporal", "weather"], measure="Confirmed", places=["United States"],
                             members=["Hot"], start="2020-07-01", end="2020-07-31"), cat, linker)
    assert refusal and "thermal" in refusal["text"]


def test_yearly_deaths_cannot_take_a_daily_condition(cat, linker):
    _, _, refusal = run(plan(datasets=["occupation", "weather"], measure="Deaths", places=["United States"],
                             members=["Science and Engineering Professionals", "High"],
                             start="2020-01-01", end="2020-12-31"), cat, linker)
    assert refusal and "per year" in refusal["text"]


def test_time_outside_the_data_is_refused(cat, linker):
    _, _, refusal = run(plan(intent="trend", measure="Confirmed", places=["California"], grain="day",
                             start="2022-01-01", end="2022-12-31"), cat, linker)
    assert refusal and refusal["facts"]["status"] == "outside_coverage" and "2021-06-10" in refusal["text"]


def test_a_grain_finer_than_the_data_is_refused(cat, linker):
    _, _, refusal = run(plan(intent="trend", datasets=["comorbidity"], measure="Deaths", places=["Texas"],
                             grain="day"), cat, linker)
    assert refusal and refusal["facts"]["status"] == "grain_not_available"


def test_quarantined_window_is_refused_as_missing_not_zero(cat, linker):
    _, _, refusal = run(plan(measure="Confirmed", places=["United States"], start="2020-02-01",
                             end="2020-03-31"), cat, linker)
    assert refusal["facts"] == {"status": "data_quarantined", "usable_from": "2020-04-09"}
    assert "not zero" in refusal["text"]


def test_italy_has_no_deaths(cat, linker):
    _, _, refusal = run(plan(measure="Deaths", places=["Italy"]), cat, linker)
    assert refusal and "cases only" in refusal["text"].replace("holds cases only", "cases only") or \
        refusal and "no deaths" in refusal["text"]


def test_adding_up_comorbidities_is_refused(cat, linker):
    _, _, refusal = run(plan(datasets=["comorbidity"], measure="Deaths", places=["Texas"], sum_overlapping=True,
                             start="2021-01-01", end="2021-01-31"), cat, linker)
    assert refusal and "overlap" in refusal["text"]


# ---------------------------------------------------------------- valid plans compile
def test_a_valid_plan_compiles(cat, linker):
    slots, notes, refusal = run(plan(intent="rank", measure="Deaths", places=["United States"], group_by="adm1",
                                     top_n=10, per_100k=True, start="2020-01-01", end="2020-12-31"), cat, linker)
    assert refusal is None and slots["per100k"] and slots["top_n"] == 10
    plans, clar = finalize(slots, cat, notes)
    assert clar is None and plans[0].group_by == "adm1" and plans[0].top_n == 10 and plans[0].measure == "Deaths"


def test_occupation_measure_defaults_to_what_the_country_holds(cat, linker):
    slots, _, refusal = run(plan(datasets=["occupation"], places=["United States"],
                                 members=["Health Professionals"], start="2020-01-01", end="2020-12-31"), cat, linker)
    assert refusal is None and slots["measure"] == "Deaths"


def test_rainy_days_condition_is_applied(cat, linker):
    slots, _, refusal = run(plan(datasets=["spatiotemporal", "weather"], measure="Confirmed", places=["Ohio"],
                                 members=["Slight precipitation", "High"], start="2020-07-01", end="2020-07-31"),
                            cat, linker)
    assert refusal is None
    assert slots["across"] == [{"cuboid": "weather", "level": "precipitation",
                                "values": ["Slight precipitation", "High"], "text": "Slight precipitation"}]


def test_align_builds_one_plan_per_data_set(cat, linker):
    slots, _, refusal = run(plan(intent="align", datasets=["ethnicity", "weather"], measure="Deaths",
                                 places=["United States"], group_by="adm1", start="2020-08-01", end="2020-08-31"),
                            cat, linker)
    assert refusal is None
    assert [p.cuboid for p in parser.align_plans(slots, cat)] == ["ethnicity", "weather"]


# ---------------------------------------------------------------- population, levels, ISCO groups
def test_population_is_an_extra_output_not_a_filter(cat, linker):
    slots, _, refusal = run(plan(intent="rank", measure="Confirmed", places=["Bangladesh"], group_by="adm2", top_n=1,
                                 start="2021-01-01", end="2021-01-01", include_population=True), cat, linker)
    assert refusal is None and slots["want_population"] and not slots["per100k"]


def test_split_uses_the_catalog_default_level(cat, linker):
    # the model chose the coarse type; the user did not name a level -> the finest recorded level
    slots, _, refusal = run(plan(intent="rank", datasets=["weather"], measure="Confirmed", places=["Feni"],
                                 group_by="thermalType", top_n=1, start="2021-01-01", end="2021-01-01"), cat, linker)
    assert refusal is None and slots["group_by"] == "thermalSubtype"
    slots, _, _ = run(plan(intent="breakdown", datasets=["comorbidity"], measure="Deaths", places=["Texas"],
                           group_by="diseaseType"), cat, linker)
    assert slots["group_by"] == "diseaseSubtype"


def test_a_named_level_is_kept(cat, linker):
    slots, _, _ = run(plan(intent="breakdown", datasets=["comorbidity"], measure="Deaths", places=["Texas"],
                           group_by="diseaseType", level_choice="as_named"), cat, linker)
    assert slots["group_by"] == "diseaseType"


def test_us_occupation_default_is_a_readable_isco_level(cat):
    # 436 individual titles would be unreadable bars: the default is the finest level with <= 40 groups
    assert cat.default_level("occupation", "individualOccupation", ["United States"]) == "majorOccupation"
    assert cat.default_level("occupation", "individualOccupation", ["Turkey"]) == "majorOccupation"


def test_a_list_of_job_titles_becomes_isco_groups(cat, linker):
    jobs = ["Nursing Professionals", "Generalist Medical Practitioners", "Ambulance Workers", "Medical Assistants",
            "Health Care Assistants"]
    slots, notes, refusal = run(plan(datasets=["occupation"], measure="Deaths", places=["United States"], members=jobs,
                                     start="2020-01-01", end="2020-12-31"), cat, linker)
    assert refusal is None
    names = {m["name"] for m in slots["members"]}
    assert names <= {"Health Professionals", "Health Associate Professionals", "Personal Care Workers"}
    assert "Health Professionals" in names and any("ISCO group" in n for n in notes)


def test_a_few_named_jobs_stay_as_asked(cat, linker):
    slots, _, _ = run(plan(datasets=["occupation"], measure="Deaths", places=["United States"],
                           members=["Nursing Professionals", "Ambulance Workers"]), cat, linker)
    assert {m["level"] for m in slots["members"]} == {"individualOccupation"}


# ---------------------------------------------------------------- Q4: compared categories are split, not summed
def test_compared_categories_are_split(cat, linker):
    slots, _, refusal = run(plan(intent="compare", datasets=["urbanicity"], measure="Confirmed",
                                 places=["United States"], members=["Metroplitan", "Nonmetropolitan"]), cat, linker,
                            "How many confirmed cases are in urban areas compared to rural areas in the United States?")
    assert refusal is None and slots["group_by"] == "urbanicityType"
    plans, clar = finalize(slots, cat, [])
    assert clar is None and plans[0].group_by == "urbanicityType"
    assert plans[0].filters["urbanicityType"] == ["Metroplitan", "Nonmetropolitan"]


def test_a_plain_total_over_two_categories_still_sums(cat, linker):
    slots, _, _ = run(plan(intent="total", datasets=["spatiotemporal", "weather"], measure="Confirmed",
                           places=["Ohio"], members=["Slight precipitation", "High"]), cat, linker,
                      "total cases in Ohio on slightly rainy and very rainy days")
    assert slots["op"] == "total" and slots["group_by"] is None


def test_vs_splits_even_a_total(cat, linker):
    slots, _, _ = run(plan(intent="total", datasets=["urbanicity"], measure="Confirmed", places=["United States"],
                           members=["Metroplitan", "Nonmetropolitan"]), cat, linker, "metro vs non-metro cases USA")
    assert slots["op"] == "compare" and slots["group_by"] == "urbanicityType"


# ---------------------------------------------------------------- Q5: hesitancy is a share of respondents
STRONG_YEAR = "Strongly disagree to vaccinate if vaccines are available after one year"


def test_hesitancy_rank_is_a_share_of_respondents(cat, linker):
    slots, _, _ = run(plan(intent="rank", datasets=["vaccinehesitancy"], group_by="country", members=[STRONG_YEAR]),
                      cat, linker, "Which countries have the strongest vaccine hesitancy for vaccines available "
                                   "after one year?")
    r = slots["ratio"]
    assert r and r["num"] == [STRONG_YEAR] and "Did not respond" not in " ".join(r["den"])
    assert all("after one year" in d for d in r["den"])
    plans, _ = finalize(slots, cat, [])
    assert [p.op for p in plans] == ["rank", "rank"] and plans[0].group_by == "country"


def test_hesitancy_single_country_and_trend_use_shares(cat, linker):
    for intent in ("total", "profile", "trend"):
        slots, _, _ = run(plan(intent=intent, datasets=["vaccinehesitancy"], places=["Denmark"],
                               start="2021-01-01", end="2021-04-30"), cat, linker, "How hesitant were Danes in 2021?")
        assert slots["ratio"], intent
        plans, _ = finalize(slots, cat, [])
        assert len(plans) == 2 and plans[0].op == ("trend" if intent == "trend" else "rank")


def test_hesitancy_split_by_answer_is_shown_as_percent(cat, linker):
    slots, _, _ = run(plan(intent="breakdown", datasets=["vaccinehesitancy"], places=["Denmark"],
                           group_by="hesitancyScore"), cat, linker, "hesitancy answers in Denmark")
    assert slots["op"] == "share" and slots["ratio"] is None


def test_raw_respondent_counts_only_when_asked(cat, linker):
    slots, _, _ = run(plan(intent="rank", datasets=["vaccinehesitancy"], group_by="country", members=[STRONG_YEAR]),
                      cat, linker, "Number of respondents who strongly disagree, by country")
    assert slots["ratio"] is None


# ---------------------------------------------------------------- Q13: places must come from the user's words
def test_an_invented_place_is_dropped_and_coverage_is_noted(cat, linker):
    slots, notes, refusal = run(plan(datasets=["occupation"], measure="Confirmed", places=["United States"],
                                     members=["Health Professionals", "Health Associate Professionals"]), cat, linker,
                                "What is the total number of confirmed cases in medical professions?")
    assert refusal is None and slots["places"] == []
    assert any("not named" in n for n in notes)
    note = slots["scope_note"]
    assert note.startswith("Answered for Slovakia") and "United States" in note and "no cases" in note
    assert "Turkey" in note and "major" in note


def test_invented_us_on_a_us_only_data_set_resolves_cleanly(cat, linker):
    slots, _, refusal = run(plan(intent="rank", datasets=["ethnicity"], measure="Deaths", places=["United States"],
                                 group_by="race", top_n=1, start="2021-01-01", end="2021-12-31"), cat, linker,
                            "Which race has the most deaths in 2021?")
    assert refusal is None and slots["places"] == [] and not slots.get("scope_note")
    plans, clar = finalize(slots, cat, [])
    assert clar is None and plans[0].group_by == "race"


@pytest.mark.parametrize("question,place", [
    ("total covid deahs in TX in Jan 2021", "Texas"),
    ("Compare daily cases in NL and Germany", "Netherlands"),
    ("Which five Polish provinces had the fewest deaths?", "Poland"),
    ("Name the Bangladeshi district with the most cases", "Bangladesh"),
    ("cases in Bavria in May 2020", "Bavaria"),
])
def test_codes_adjectives_and_typos_are_grounded(cat, linker, question, place):
    slots, _, refusal = run(plan(places=[place]), cat, linker, question)
    assert refusal is None and [p["name"] for p in slots["places"]] == [place]


def test_a_refine_keeps_the_previous_places(cat, linker):
    class Last:
        question = "cases in Croatia in winter 2020"
        slots = {"places": [{"level": "country", "name": "Croatia", "iri": None, "path": ["Croatia", "Europe"]}]}
    slots, _, _ = run(plan(followup_mode="refine", places=["Croatia"], measure="Deaths"), cat, linker,
                      "and the deaths?", Last())
    assert [p["name"] for p in slots["places"]] == ["Croatia"]


def test_a_name_at_two_levels_follows_the_other_members(cat, linker):
    # "Paramedical Practitioners" is an ISCO minor group and a job title: with other minor groups, the group
    slots, _, refusal = run(plan(datasets=["occupation"], measure="Confirmed",
                                 members=["Medical Doctors", "Nursing and Midwifery Professionals",
                                          "Paramedical Practitioners"]), cat, linker, "cases in medical professions")
    assert refusal is None and {m["level"] for m in slots["members"]} == {"minorOccupation"}


def test_an_explicit_by_country_is_not_replaced_by_a_list_of_answers(cat, linker):
    answers = [a for a in (m["name"] for m in cat.members_of("hesitancyScore")) if "after one year" in a]
    slots, _, _ = run(plan(intent="rank", datasets=["vaccinehesitancy"], group_by="country", members=answers),
                      cat, linker, "Where were people most reluctant to take a vaccine available in a year?")
    assert slots["group_by"] == "country" and slots["ratio"]
    assert not any("Did not respond" in n for n in slots["ratio"]["num"])
    assert all(m["level"] not in ("hesitancyScore",) for m in slots["members"])
