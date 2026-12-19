"""Phase 5: entity linking, dates, rules -> plans, follow-ups, explain, narration grounding. Offline."""
import pytest

from backend.catalog import Catalog
from backend.entities import EntityLinker, Extraction, fold, parse_time

ON = "http://e.org/o#"


def m(level, name, iri, parent=None):
    return {"level": level, "name": name, "iri": ON + iri, "parent": ON + parent if parent else None, "id": None,
            "graphs": ["spatioTemporalDataset"]}


MEMBERS = [
    m("continent", "North America", "Cont#1"), m("continent", "Europe", "Cont#2"),
    m("country", "United States", "Country#22", "Cont#1"), m("country", "Germany", "Country#11", "Cont#2"),
    m("adm1", "Ohio", "ADM1#1", "Country#22"), m("adm1", "Kansas", "ADM1#2", "Country#22"),
    m("adm1", "Washington", "ADM1#3", "Country#22"), m("adm1", "Bavaria", "ADM1#4", "Country#11"),
    m("adm2", "Logan County", "ADM2#1", "ADM1#1"), m("adm2", "Logan County", "ADM2#2", "ADM1#2"),
    m("adm2", "Ohio County", "ADM2#3", "ADM1#2"), m("adm2", "Washington County", "ADM2#4", "ADM1#1"),
    m("adm2", "White County", "ADM2#5", "ADM1#2"), m("adm2", "Pisa (PI)", "ADM2#6", "ADM1#4"),
    m("race", "White", "Race#1"), m("pollutant", "Particulate Matter 2.5", "Pol#1"),
]


@pytest.fixture(scope="module")
def linker():
    return EntityLinker(Catalog({"levels": {}, "cuboids": {}}, MEMBERS))


def names(ex):
    return [(e.level, e.name, e.path[1] if len(e.path) > 1 else None) for e in ex.places]


# ---------- entities ----------

@pytest.mark.parametrize("q,expected", [
    ("cases in the USA", [("country", "United States", "North America")]),
    ("cases in Bavarai", [("adm1", "Bavaria", "Germany")]),                     # typo, fuzzy
    ("Bayern vs Germany", [("adm1", "Bavaria", "Germany"), ("country", "Germany", "Europe")]),
    ("Logan County, Ohio", [("adm2", "Logan County", "Ohio")]),                 # parent decides; "county" is not Ohio's
    ("Logan County in Kansas", [("adm2", "Logan County", "Kansas")]),
    ("Washington state", [("adm1", "Washington", "United States")]),
    ("Washington county", [("adm2", "Washington County", "Ohio")]),            # level word decides
    ("Washington", [("adm1", "Washington", "United States")]),                  # across levels: the higher wins
    ("Pisa", [("adm2", "Pisa (PI)", "Bavaria")]),                               # bare form of "Pisa (PI)"
])
def test_places(linker, q, expected):
    assert names(linker.extract(q)) == expected


def test_same_level_collision_is_ambiguous(linker):
    ex = linker.extract("Logan County cases")
    assert ex.places == [] and len(ex.ambiguous) == 1 and len(ex.ambiguous[0]["candidates"]) == 2


def test_common_words_are_not_counties(linker):
    ex = linker.extract("deaths among white people")
    assert [(e.level, e.name) for e in ex.members] == [("race", "White")] and not ex.places
    assert names(linker.extract("White County deaths")) == [("adm2", "White County", "Kansas")]


def test_members_measures_numbers(linker):
    ex = linker.extract("top 5 PM2.5 bands")
    assert [e.name for e in ex.members] == ["Particulate Matter 2.5"] and ex.numbers == [5]
    assert linker.extract("how many people died").measure == "Deaths"
    assert linker.extract("new infections").measure == "Confirmed"


def test_fold():
    assert fold("Baden-Württemberg") == "baden wurttemberg" and fold("Andaluc�a") == "andaluca"


@pytest.mark.parametrize("q,start,end", [
    ("in 2021", "2021-01-01", "2021-12-31"),
    ("in March 2021", "2021-03-01", "2021-03-31"),
    ("on 15 March 2021", "2021-03-15", "2021-03-15"),
    ("between June 2020 and August 2020", "2020-06-01", "2020-08-31"),
    ("since April 2022", "2022-04-01", "2022-12-31"),
    ("until 2020-06-30", "2020-01-01", "2020-06-30"),
    ("Q2 2021", "2021-04-01", "2021-06-30"),
    ("first half of 2022", "2022-01-01", "2022-06-30"),
    ("summer 2020", "2020-06-01", "2020-08-31"),
    ("winter 2021", "2021-12-01", "2022-02-28"),
    ("in 2020 and 2021", "2020-01-01", "2021-12-31"),
    ("in 2019", "2020-01-01", "2020-01-01"),                                     # clamped, with a note
])
def test_dates(q, start, end):
    ex = Extraction()
    parse_time(q, ex)
    assert (ex.start, ex.end) == (start, end)


def test_month_without_year_says_so():
    ex = Extraction()
    parse_time("cases in May", ex)
    assert ex.start == "2020-05-01" and "2020 assumed" in ex.notes[0]
    ex2 = Extraction()
    parse_time("we may see more", ex2)
    assert ex2.start is None                                                     # "may" the verb


# ---------- rules -> plans (synthetic cube) ----------

@pytest.fixture
def assistant(synthetic, synthetic_catalog):
    from backend.answer import Assistant
    return Assistant(synthetic[0], synthetic_catalog)


def plans_of(assistant, q, last=None):
    from backend.nlu import understand
    u = understand(q, assistant.linker, assistant.cat, last)
    return u, [p.to_dict() for p in u.plans]


@pytest.mark.parametrize("q,op,expect", [
    ("Top states in Germany", "rank", {"group_by": "adm1", "filters": {"country": ["Germany"]}, "top_n": 10}),
    ("Which countries had the fewest cases?", "rank", {"group_by": "country", "order": "asc"}),
    ("Compare Germany and Italy", "compare", {"group_by": "country", "filters": {"country": ["Germany", "Italy"]}}),
    ("Germany vs Italy over time", "trend", {"series_by": "country"}),
    ("Daily cases in Italy", "trend", {"filters": {"country": ["Italy"]}}),
    ("Share of cases by country", "share", {"group_by": "country"}),
    ("Deaths by country in January 2020", "rank", {"measure": "Deaths", "time": {"start": "2020-01-01", "end": "2020-01-31", "grain": None}}),
    ("Cases by hesitancy score", "breakdown", {"cuboid": "vaccinehesitancy", "group_by": "hesitancyScore"}),
    ("PM2.5 bands in Bavaria", "breakdown", {"cuboid": "airpollution", "group_by": "pollution",
                                              "filters": {"pollutant": ["PM2.5"], "adm1": ["Bavaria"]}}),
])
def test_rules_to_plans(assistant, q, op, expect):
    u, plans = plans_of(assistant, q)
    assert u.op == op and len(plans) == 1
    for k, v in expect.items():
        assert plans[0][k] == v, (k, plans[0][k])


def test_trend_grain_from_the_window(assistant):
    _, p = plans_of(assistant, "Cases in Italy over time in January 2020")
    assert p[0]["time"]["grain"] == "day"                                        # <= 92 days -> daily
    _, p = plans_of(assistant, "Cases in Italy over time")
    assert p[0]["time"]["grain"] == "month"


def test_places_at_different_levels_become_one_plan_each(assistant):
    u, p = plans_of(assistant, "Bavaria vs Italy")
    assert u.op == "compare" and [x["group_by"] for x in p] == ["adm1", "country"]


def test_county_words_inside_a_name_are_not_a_grouping(assistant):
    u, p = plans_of(assistant, "Tell me about Roma")
    assert u.op == "profile" and p[0]["filters"]["adm2"][0].endswith("ADM2#70")  # adm2 by IRI (names repeat)
    assert p[0]["series_by"] is None                                               # no "by county" grouping


# ---------- the whole assistant: memory, follow-ups, clarification, explain ----------

def test_conversation(assistant):
    a1 = assistant.ask("Top countries by cases in January 2020", "s")
    assert a1.op == "rank" and [r["group"] for r in a1.data[0]] == ["Italy", "Germany"]
    a2 = assistant.ask("and deaths?", "s")
    assert a2.followup and a2.plans[0]["measure"] == "Deaths" and a2.plans[0]["group_by"] == "country"
    a3 = assistant.ask("their trend", "s")
    assert a3.op == "trend" and a3.plans[0]["filters"]["country"] == ["Italy"]   # Germany's deaths are empty
    e = assistant.ask("what does this chart show?", "s")
    assert e.op == "explain" and "line chart" in e.text and "their trend" in e.text
    a4 = assistant.ask("what about Germany?", "s")        # Germany has no deaths: said, not drawn as zeros
    assert a4.op == "trend" and "holds no deaths for Germany" in a4.text


def test_explain_with_nothing_to_explain(assistant):
    a = assistant.ask("explain this chart", "fresh")
    assert a.op == "explain" and "no chart yet" in a.text.lower()


def test_help(assistant):
    assert "Top 10" in assistant.ask("help", "h").text


def test_impossible_requests_are_explained(assistant):
    a = assistant.ask("Cases by race in Italy", "x")
    assert a.clarification and "cannot answer" in a.clarification


def test_template_text_is_grounded(assistant):
    from backend.narrator import ungrounded_numbers
    a = assistant.ask("Compare Germany and Italy in January 2020", "g")
    assert a.narration_source == "template" and not ungrounded_numbers(a.text, a.facts)
    assert "2020" in a.text and "Italy" in a.text


def test_grounding_check_catches_invented_numbers():
    from backend.narrator import ungrounded_numbers
    facts = {"items": [{"name": "Italy", "value": 1234567.0}], "window": "2021"}
    assert ungrounded_numbers("Italy had 1.2 million cases in 2021.", facts) == []
    assert ungrounded_numbers("Italy had 1,234,567 cases, 40% more than 2020.", facts) == ["40"]


# ---------- memory ----------

def test_memory_is_bounded_and_expires():
    from backend.memory import ConversationStore, Turn
    now = [0.0]
    store = ConversationStore(max_turns=3, ttl_seconds=60, clock=lambda: now[0])
    for i in range(5):
        store.add("a", Turn(question=f"q{i}", slots={}))
    assert [t.question for t in store.history("a")] == ["q2", "q3", "q4"]
    now[0] = 61
    assert store.last("a") is None and len(store) == 0


def test_a_phrase_is_never_fuzzily_read_as_one_place_name(linker):
    # "as well" once matched "Caswell" (a county): a typo keeps the word count and the first letter
    ex = linker.extract("tell the total in Bavaria as well")
    assert [p.name for p in ex.places] == ["Bavaria"]
    assert [p.name for p in linker.extract("cases in Bavarai").places] == ["Bavaria"]
