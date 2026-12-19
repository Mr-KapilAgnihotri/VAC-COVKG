"""Guard rails and rule fixes found by testing the real LLM (Groq) on the mirror, 29 Nov 2026. Offline."""
import pytest

from backend.entities import EntityLinker, Extraction, parse_time
from backend.nlu import merge_llm, understand

SLOTS = {"op": "trend", "cuboid": "spatiotemporal", "measure": "Confirmed", "group_by": None, "places": [],
         "start": None, "end": None, "top_n": None}


@pytest.fixture
def linker(synthetic_catalog):
    return EntityLinker(synthetic_catalog)


def test_cuboid_switch_needs_a_dimension_of_that_cuboid(synthetic_catalog, linker):
    out, _ = merge_llm(SLOTS, set(), {"cuboid": "airpollution"}, synthetic_catalog, linker, "India month by month")
    assert out["cuboid"] == "spatiotemporal"
    out, _ = merge_llm(SLOTS, set(), {"cuboid": "airpollution", "group_by": "pollution"}, synthetic_catalog, linker, "x")
    assert out["cuboid"] == "airpollution"


def test_top_n_only_when_the_question_has_a_number(synthetic_catalog, linker):
    out, _ = merge_llm(SLOTS, set(), {"top_n": 1}, synthetic_catalog, linker, "where was it worst?")
    assert out["top_n"] is None
    out, _ = merge_llm(SLOTS, set(), {"top_n": 3}, synthetic_catalog, linker, "the three worst")
    assert out["top_n"] == 3


def test_a_window_outside_the_data_is_ignored(synthetic_catalog, linker):
    out, changed = merge_llm(SLOTS, set(), {"start": "2025-01-01", "end": "2025-12-31"}, synthetic_catalog, linker,
                             "last year")
    assert out["start"] is None and "time" not in changed


@pytest.mark.parametrize("q,start,end", [
    ("five worst-hit states last year", "2022-01-01", "2022-12-31"),
    ("cases this year", "2022-01-01", "2022-12-31"),
    ("in the past three months", "2022-10-01", "2022-12-31"),
    ("last 6 months", "2022-07-01", "2022-12-31"),
])
def test_relative_dates_count_back_from_the_end_of_the_data(q, start, end):
    ex = Extraction()
    parse_time(q, ex)
    assert (ex.start, ex.end) == (start, end) and "2022" in ex.notes[0]


def test_number_words(synthetic_catalog, linker):
    u = understand("the three countries with most cases", linker, synthetic_catalog)
    assert u.plans[0].top_n == 3


def test_share_of_a_member_is_its_share_among_its_siblings(synthetic_catalog, linker):
    u = understand("What share of deaths happened in hospitals?", linker, synthetic_catalog)
    assert u.op == "breakdown" and u.plans[0].group_by == "deathPlaceSubtype"
    assert u.slots["highlight"] == ["Inpatient"] and "deathPlaceSubtype" not in u.plans[0].filters


def test_per_level_means_a_ranking(synthetic_catalog, linker):
    assert understand("cases per state in Germany", linker, synthetic_catalog).op == "rank"


def test_a_coarse_country_gets_a_clear_refusal(synthetic, synthetic_catalog):
    from backend.answer import Assistant
    a = Assistant(synthetic[0], synthetic_catalog).ask("cases per county in Bavaria", "r")
    assert "Germany is recorded only by state / region" in a.text


def test_unclassified_countries_are_described_plainly(synthetic, synthetic_catalog):
    from backend import query_builder as qb
    r = qb.execute(qb.CubePlan(op="rank", cuboid="occupation", group_by="country"), synthetic[0], synthetic_catalog)
    assert any("too little data to tell daily counts from running totals" in c for c in r.caveats)


def test_a_year_is_not_a_top_n_and_the_measure_stays_with_the_rules(synthetic_catalog, linker):
    out, _ = merge_llm(SLOTS, set(), {"top_n": 1, "measure": "Deaths"}, synthetic_catalog, linker,
                       "Where was the pandemic worst in Europe during 2021?")
    assert out["top_n"] is None and out["measure"] == "Confirmed"


def test_filler_sentences_are_removed():
    from backend.narrator import _drop_filler
    t = "Italy had the most cases. No caveats are noted in the data. Germany came second."
    assert _drop_filler(t) == "Italy had the most cases. Germany came second."
    assert _drop_filler("No additional caveats were noted.") == ""


def test_covid_19_is_not_an_invented_number():
    from backend.narrator import ungrounded_numbers
    assert ungrounded_numbers("The COVID-19 pandemic hit Germany hardest.", {"items": []}) == []
    assert ungrounded_numbers("Germany had 19 waves.", {"items": []}) == ["19"]


def test_a_ranking_does_not_offer_the_sum_of_its_bars(synthetic, synthetic_catalog):
    from backend.answer import Assistant
    bot = Assistant(synthetic[0], synthetic_catalog)
    assert "sum_of_values_shown" not in bot.ask("Top countries by cases", None).facts
    assert "sum_of_values_shown" in bot.ask("Share of cases by country", None).facts


def test_covid_19_with_a_non_breaking_hyphen():
    from backend.narrator import ungrounded_numbers
    assert ungrounded_numbers("New COVID‑19 cases rose.", {"items": []}) == []


def test_geographic_grouping_stays_with_the_rules(synthetic_catalog, linker):
    out, _ = merge_llm(SLOTS, set(), {"group_by": "adm1"}, synthetic_catalog, linker, "worst in Europe")
    assert out["group_by"] is None
    out, _ = merge_llm(SLOTS, set(), {"group_by": "hesitancyScore"}, synthetic_catalog, linker, "by score")
    assert out["group_by"] == "hesitancyScore"


def test_in_a_conversation_llm_slots_do_not_override_memory(synthetic, synthetic_catalog, monkeypatch):
    """Groq answered "their trend" with a new window and a country; the remembered ones must win."""
    from backend import nlu
    from backend.answer import Assistant

    class FakeLLM:
        enabled = True

        def complete_json(self, *a, **k):
            return {"op": "trend", "start": "2020-01-01", "end": "2022-12-31", "grain": "day",
                    "places": ["Germany"], "series_by": "adm1"}

    bot = Assistant(synthetic[0], synthetic_catalog)
    bot.ask("Top countries by cases in January 2020", "c")               # rules only (USE_LLM=false)
    monkeypatch.setattr(nlu, "get_llm", lambda: FakeLLM())
    a = bot.ask("their trend", "c")
    p = a.plans[0]
    assert p["time"]["start"] == "2020-01-01" and p["time"]["end"] == "2020-01-31"   # remembered window
    assert p["filters"] == {"country": ["Italy", "Germany"]}                         # the places on screen


def test_thin_space_thousands_are_normalised(monkeypatch):
    from backend import narrator

    class FakeLLM:
        enabled = True

        def complete(self, *a, **k):
            return "Bavaria peaked at 381 556 cases in November."
    monkeypatch.setattr(narrator, "get_llm", lambda: FakeLLM())
    text, src = narrator.narrate("q", "c", {"items": [{"name": "Bavaria", "value": 381556.0}]}, "template")
    assert src == "llm" and "381,556" in text
