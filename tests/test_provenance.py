"""Phase D.5: provenance of every number, the grounding rules, and the independent recompute.
Offline: synthetic cubes, no LLM. The 13 questions on the real data are at the end (realdata)."""
import json
import os

import pytest

from backend import grounding as g
from backend import provenance as pv
from backend import query_builder as qb
from backend.query_builder import CubePlan, TimeSpec
from backend.verify import recompute, verify

FACTS = {"measure": "deaths", "window": "2020", "groups_shown": 7,
         "items": [{"name": "Texas", "value": 45120.0, "share_percent": 46.12}, {"name": "California", "value": 30544.0}],
         "caveats": ["the running totals of 3,111 regions before 2020-04-09 were set aside"]}
INDEX = g.facts_index(FACTS)


def unsourced(text, extra="", facts=FACTS):
    return g.trace(text, g.facts_index(facts), extra)[1]


# ---------------------------------------------------------------- fail closed on data values only
@pytest.mark.parametrize("text", [
    "In 2020, the top 10 states had COVID-19 deaths.", "Data runs from 2020-04-09 to 10 June 2021.",
    "Only 3 states are shown.", "The rate is per 100,000 people.", "On January 1, 2021 nothing changed.",
    "SARS-CoV-2 spread; COVID\u201119 rose.", "ISCO-08 groups are used.", "The first 5 months are missing.",
    "These percentages add up to more than 100%.",
])
def test_years_counts_and_names_never_trip_the_rule(text):
    assert unsourced(text) == []


@pytest.mark.parametrize("text,bad", [
    ("Texas had 45,120 deaths.", []), ("Texas had about 45,000 deaths.", []), ("a share of 46.1%", []), ("46%", []),
    ("3,111 regions were set aside", []),
    ("Texas had 45,999 deaths.", ["45,999"]), ("a share of 46.9%", ["46.9"]), ("Texas had 7 deaths.", ["7"]),
    ("with a value of 3.", ["3"]), ("9 deaths were recorded", ["9"]), ("Texas had 19 waves", ["19"]),
])
def test_data_values_must_be_facts(text, bad):
    # 7 is a fact ("groups_shown"), but describes the chart, not deaths; 9 occurs only inside a date
    assert unsourced(text) == bad


def test_a_member_name_with_a_number_is_not_a_value():
    facts = {"items": [{"name": "Particulate Matter 10", "value": 512.0}]}
    assert unsourced("Particulate Matter 10 had 512 cases.", facts=facts) == []


# ---------------------------------------------------------------- the right number on the right name
@pytest.mark.parametrize("text", [
    "Texas had 45,120 deaths and California 30,544.", "There were 45,120 deaths in Texas and 30,544 in California.",
    "Texas and California had 45,120 and 30,544 deaths.", "Texas leads. The highest was 45,120.",
])
def test_correct_pairs_pass(text):
    assert g.swapped_values(text, INDEX) == []


@pytest.mark.parametrize("text", ["Texas had 30,544 deaths and California 45,120.",
                                  "There were 30,544 deaths in Texas and 45,120 in California.",
                                  "California had 45,120 deaths."])
def test_swapped_pairs_are_caught(text):
    assert g.swapped_values(text, INDEX)


def test_the_narrator_falls_back_when_values_are_swapped(monkeypatch):
    from backend import narrator

    class Fake:
        enabled = True

        def complete(self, *a, **k):
            return "Texas had 30544.0 deaths and California 45120.0."
    monkeypatch.setattr(narrator, "get_llm", lambda: Fake())
    assert narrator.narrate("q", "c", FACTS, "template") == ("template", "template")
    Fake.complete = lambda self, *a, **k: "Texas had 45120.0 deaths."
    assert narrator.narrate("q", "c", FACTS, "template") == ("Texas had 45,120 deaths.", "llm")


def test_sentences_join_back_and_markers_come_from_the_facts():
    text = "Texas had 45,120 deaths. That is 46.12% of all.\n\n**Note:** nothing else (see 2020)."
    assert "".join(g.sentences(text)) == text
    index = g.facts_index(FACTS, lambda key, path: (1, 2) if key == "share_percent" else (1,))
    assert g.with_markers(text, index) == \
        "Texas had 45,120 deaths [1]. That is 46.12% of all [1] [2].\n\n**Note:** nothing else (see 2020)."


# ---------------------------------------------------------------- the provenance object
@pytest.fixture
def bot(synthetic, synthetic_catalog):
    from backend.answer import Assistant
    return Assistant(synthetic[0], synthetic_catalog)


@pytest.fixture(scope="module")
def bot2(audited):
    from backend.answer import Assistant
    return Assistant(*audited)


def test_an_answer_carries_its_provenance(bot):
    a = bot.ask("Top 3 German states by cases in 2020")
    p = a.provenance
    assert p["version"] == 1 and p["status"] == "answered"
    assert "cases" in p["understood_as"] and "Germany" in p["understood_as"] and "2020" in p["understood_as"]
    s = p["sources"][0]
    assert s["id"] == 1 and s["title"] == "CovKG Cases and deaths" and s["named_graph"].endswith("spatioTemporalDataset")
    assert all(c["passed"] for c in p["checks"]) and "[1]" not in a.text       # one source: no markers needed
    assert len(p["queries"]) == len(a.sparql) and len(p["verify"]["plans"]) == len(p["verify"]["data"])
    json.dumps(a.to_dict())                                                    # the /ask response


def test_the_compact_block_has_no_iris_or_sparql(bot2):
    a = bot2.ask("Deaths in the United States by comorbidity")
    block = "\n".join([*pv.summary_lines(a.provenance), pv.formula_line(a.provenance), a.provenance["understood_as"]])
    assert "http" not in block and "SELECT" not in block and "÷" in block


def test_two_sources_are_numbered_and_the_denominator_query_is_shown(bot2):
    a = bot2.ask("Deaths in the United States by comorbidity")
    p = a.provenance
    assert [s["cuboid"] for s in p["sources"]] == ["comorbidity", "placeofdeath"]
    assert "[1] [2]" in a.text and any("denominator" in q["purpose"] for q in p["queries"])
    c = p["calculations"][0]
    assert c["result"] == pytest.approx(100 * c["numerator"] / c["denominator"], abs=0.01) and c["sources"] == [1, 2]
    rule = next(r for r in p["rules"] if r["id"] == "max_is_total")
    assert "all-ages total" in rule["why"] and "age-group" in rule["why"]


def test_shares_state_their_whole(bot):
    a = bot.ask("Share of cases by country in 2020")
    assert a.provenance["calculations"]
    for c in a.provenance["calculations"]:
        assert c["result"] == pytest.approx(100 * c["numerator"] / c["denominator"], abs=0.01)


def test_a_refusal_cites_the_catalog_and_invites_no_recompute(bot):
    a = bot.ask("How many deaths among occupation Engineers in 2020 at warm temperature?")
    p = a.provenance
    assert a.clarification and p["status"] == "refused" and p["verify"] is None
    assert [s["kind"] for s in p["sources"]] == ["catalog"] and not p["execution"]["queried"]


def test_an_unsourced_sentence_is_withheld(bot, monkeypatch):
    from backend import answer
    monkeypatch.setattr(answer, "narrate", lambda q, c, f, t: (t + " Experts expect 987,654 cases.", "template"))
    a = bot.ask("Top 3 German states by cases in 2020")
    assert "987,654" not in a.text and "Bavaria" in a.text
    assert not a.provenance["checks"][0]["passed"] and any("withheld" in c for c in a.caveats)


def test_small_survey_samples_are_flagged(bot):
    a = bot.ask("Which countries have the strongest vaccine hesitancy for vaccines available after one year?")
    few = [i for i in a.facts["items"] if i.get("respondents", 100) < 100]
    assert bool(few) == any("small sample" in c for c in a.caveats)


def test_links_are_only_covkgs_own():
    from mirror.fingerprint import clean_link
    assert clean_link("http://www.wikidata.org/entiy/Q42") == ("wikidata", "https://www.wikidata.org/wiki/Q42")
    assert clean_link("http://sws.geonames.org/1210997/") == ("geonames", "https://www.geonames.org/1210997")
    assert clean_link("http://example.org/x") is None
    links = json.loads((pv.DATA_DIR / "member_links.json").read_text(encoding="utf-8"))
    assert not any("#DiseaseSubtype#" in k or "#Race#" in k for k in links)
    prints = json.loads((pv.DATA_DIR / "dump_fingerprints.json").read_text(encoding="utf-8"))["graphs"]
    assert len(prints) == 10 and all(len(v["sha256"]) == 64 for v in prints.values())


# ---------------------------------------------------------------- the independent recompute
PLANS = {
    "running totals, ranking": dict(op="rank", measure="Confirmed", group_by="adm1", top_n=3, time=TimeSpec("2020-01-01", "2020-12-31")),
    "whole range by country": dict(op="rank", measure="Confirmed", group_by="country"),
    "deaths by country": dict(op="rank", measure="Deaths", group_by="country"),
    "one region": dict(op="rank", measure="Confirmed", group_by="adm1", filters={"adm1": ["Bavaria"]}),
    "trend by month": dict(op="trend", measure="Confirmed", series_by="country", time=TimeSpec("2020-01-01", "2020-12-31", "month")),
    "trend by day": dict(op="trend", measure="Confirmed", filters={"country": ["Germany"]}, time=TimeSpec("2020-01-01", "2020-12-31", "day")),
}


@pytest.mark.parametrize("name", PLANS)
def test_the_recompute_agrees_with_the_templates(name, bot):
    r = qb.execute(CubePlan(cuboid="spatiotemporal", **PLANS[name]), bot.store, bot.cat)
    v = verify([r.plan.to_dict()], [r.df.to_dict("records")], bot.store, bot.cat)
    assert len(r.df) and v["matched"], v["results"][0]["differences"]
    x = v["results"][0]
    assert x["records_matched"] >= x["records_used"] > 0 and x["sample"]


QUESTIONS = ["Deaths in the United States by race", "Deaths in the United States by comorbidity",
             "What share of US deaths happened in nursing homes?", "PM2.5 bands in South Africa",
             "Cases among engineers in Slovakia on hot days", "Cases in Slovakia by temperature",
             "How many cases among engineers in Slovakia in 2020?", "How many deaths among occupation Engineers in 2020?",
             "Which countries have the strongest vaccine hesitancy for vaccines available after one year?",
             "Monthly cases in India in 2020", "How many confirmed cases are in urban areas compared to rural areas in the United States?"]


@pytest.mark.parametrize("which", ["plain", "audited"])
def test_the_recompute_agrees_on_every_kind_of_question(which, bot, bot2):
    b, done = (bot if which == "plain" else bot2), 0
    for q in QUESTIONS:
        p = b.ask(q).provenance
        assert all(c["passed"] for c in p["checks"]), (q, p["checks"])
        if p["verify"]:
            v = verify(p["verify"]["plans"], p["verify"]["data"], b.store, b.cat)
            assert v["matched"], (q, [r["differences"] for r in v["results"]])
            done += 1
    assert done >= 7


def test_a_wrong_answer_does_not_match(bot):
    r = qb.execute(CubePlan(cuboid="spatiotemporal", **PLANS["running totals, ranking"]), bot.store, bot.cat)
    rows = r.df.to_dict("records")
    v = verify([r.plan.to_dict()], [[dict(rows[0], value=rows[0]["value"] + 1), *rows[1:]]], bot.store, bot.cat)
    assert not v["matched"] and v["results"][0]["differences"][0]["what"] == rows[0]["group"]
    v = verify([r.plan.to_dict()], [rows[1:]], bot.store, bot.cat)              # the top group left out
    assert not v["matched"]


def test_records_set_aside_are_counted_with_their_reason(audited):
    store, cat = audited
    plan = CubePlan(op="rank", cuboid="spatiotemporal", measure="Confirmed", group_by="country", filters={"country": ["Italy"]})
    _, stats = recompute(plan, store, cat)
    assert stats["records_matched"] - stats["records_used"] == sum(stats["set_aside"].values()) == 1


def test_verify_endpoint(bot, monkeypatch):
    from fastapi.testclient import TestClient
    from backend import main
    monkeypatch.setattr(main, "get_assistant", lambda: bot)
    c = TestClient(main.app)
    a = c.post("/ask", json={"question": "Top 3 German states by cases in 2020"}).json()
    assert a["provenance"]["sources"]
    assert c.post("/verify", json=a["provenance"]["verify"]).json()["matched"] is True
    bad = {"plans": [{"op": "rank", "cuboid": "x\" } DROP", "group_by": "country"}], "data": [[]]}
    assert c.post("/verify", json=bad).status_code == 422


def test_the_pdf_has_sources_and_a_full_appendix(bot2):
    import io

    from pypdf import PdfReader

    from backend.report import build_pdf
    a = bot2.ask("Deaths in the United States by comorbidity").to_dict()
    pdf, _ = build_pdf([a], render_charts=False)
    pages = [p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages]
    start = next(i for i, t in enumerate(pages) if "Appendix" in t)
    body, appendix = "\n".join(pages[:start]), "\n".join(pages[start:])
    assert "Sources" in body and "Understood as" in body and "SELECT" not in body and "http" not in body
    assert f"SPARQL {len(a['sparql'])} of {len(a['sparql'])}" in appendix and "all-ages total" in appendix


# ---------------------------------------------------------------- exit test: the 13 questions, real data
MIRROR = pv.DATA_DIR / "mirror" / "CURRENT"


@pytest.fixture(scope="module")
def real():
    from backend.answer import Assistant
    from store import make_store
    return Assistant(make_store(timeout=1800))


@pytest.mark.realdata
@pytest.mark.skipif(not os.path.exists(MIRROR), reason="needs the real mirror")
@pytest.mark.parametrize("n", range(1, 14))
def test_exit_every_number_traces_and_recomputes(real, n):
    from benchmarks.gold_set import SCORED
    a = real.ask(next(x for x in SCORED if x["id"] == f"CQ{n}.1")["q"])
    p = a.provenance
    assert p["understood_as"] and p["sources"] and all(c["passed"] for c in p["checks"])
    if a.clarification:
        assert p["sources"][0]["kind"] == "catalog"
        return
    assert all(s.get("sha256") for s in p["sources"] if s["kind"] == "covkg") and pv.formula_line(p)
    v = verify(p["verify"]["plans"], p["verify"]["data"], real.store, real.cat)
    assert v["matched"], [r["differences"] for r in v["results"]]
