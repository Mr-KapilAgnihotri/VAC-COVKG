"""Phase A: the gold set is well formed and the harness scores the way docs/BASELINE_PHASE_A.md says (offline)."""
from __future__ import annotations

import json

import pytest

from benchmarks import gold_eval as G
from benchmarks.gold_set import ALL, OWNER, PARAPHRASE, SCORED

OUTCOMES = {"answer", "refuse", "catalog", "text", "why"}
KNOWN = {"outcome", "op", "cuboids", "measure", "places", "members", "members_any", "start", "end", "grain",
         "group_by", "top_n", "per100k", "chart", "caveat", "reason", "status", "split", "counts", "respondent_share"}


def test_gold_set_shape():
    owner = [x for x in OWNER if x["group"] != "seed"]
    assert [x["id"] for x in owner] == [f"O{i:02d}" for i in range(1, 41)]
    groups = [x["group"] for x in owner]
    assert (groups.count("paraphrase"), groups.count("multiturn"), groups.count("cross"), groups.count("trap")) == (15, 10, 10, 5)
    assert len(PARAPHRASE) == 65 and len({x["id"] for x in ALL}) == len(ALL)
    for x in SCORED:
        e = x["expect"]
        assert e["outcome"] in OUTCOMES and set(e) <= KNOWN, x["id"]
        assert e["outcome"] != "refuse" or e.get("reason"), x["id"]      # a refusal must name its reason


def test_every_follow_up_has_its_seed_first():
    seen = set()
    for x in OWNER:
        if x.get("thread"):
            assert x["group"] == "seed" or x["thread"] in seen, x["id"]
            seen.add(x["thread"])


def _got(**kw):
    base = {"outcome": "answer", "op": "total", "cuboids": ["spatiotemporal"], "measure": "Deaths", "places": ["Texas"],
            "members": [], "start": "2021-01-01", "end": "2021-01-31", "grain": None, "group_by": None,
            "top_n": None, "per100k": False}
    base.update(kw)
    return base


def test_plan_scoring_field_by_field():
    item = {"expect": {"outcome": "answer", "op": ["total", "rank"], "measure": "Deaths", "places": ["Texas"],
                       "members_any": ["Health Professionals", "Medical Doctors"], "per100k": True}}
    s = G.score_plan(item, _got(members=["medical doctors"], per100k=True))
    assert s["plan_ok"] and all(s["fields"].values())                    # member names compare case-insensitively
    s = G.score_plan(item, _got(places=["Texas", "Ohio"], per100k=False))
    assert not s["plan_ok"] and not s["fields"]["places"] and not s["fields"]["per100k"]
    # cuboids: the plan must touch at least the expected ones
    assert G.field_ok("cuboids", ["occupation"], _got(cuboids=["occupation", "weather"]))
    assert not G.field_ok("cuboids", ["occupation", "weather"], _got(cuboids=["occupation"]))


def test_refusal_items_score_the_outcome_only_in_plan_mode():
    item = {"expect": {"outcome": "refuse", "reason": ["temperature"]}}
    assert G.score_plan(item, _got(outcome="refuse"))["plan_ok"]
    assert not G.score_plan(item, _got())["plan_ok"]


def test_numbers_in_text_skip_dates_and_years():
    nums = [raw for _, _, raw in G.numbers_in_text("On 2021-01-01 and January 5, 2021 Texas had 2,010 deaths (46.1%) in 2020.")]
    assert nums == ["2,010", "46.1%"]


def test_covid_19_is_a_name_and_the_question_s_numbers_are_grounded():
    assert G.numbers_in_text("COVID-19 deaths: 2,010") [0][2] == "2,010" and len(G.numbers_in_text("COVID-19")) == 0
    assert G.grounded("Rates per 100,000 people.", {"facts": {}}, "deaths per 100,000 people") == (1, [])


def test_grounding_accepts_rounding_and_percent_of_a_share():
    facts = {"facts": {"total": 2_243_565, "items": [{"name": "X", "share": 0.4613}]}, "table": []}
    n, bad = G.grounded("California had 2.2 million cases, 2,243,565 exactly; X was 46.1% of them.", facts)
    assert (n, bad) == (3, [])
    n, bad = G.grounded("Texas had 4,017 deaths.", facts)
    assert (n, bad) == (1, ["4,017"])


def test_full_scoring_of_refusals_charts_and_caveats():
    refuse = {"expect": {"outcome": "refuse", "reason": ["temperature"]}}
    a = {"text": "I cannot answer that from CovKG: US weather has no temperature.", "clarification": "x", "table": []}
    assert G.score_full(refuse, a)["outcome_ok"]
    a2 = {"text": "Texas had 2,010 deaths.", "table": [{"v": 2010}], "facts": {"total": 2010}, "chart_kind": "none"}
    assert not G.score_full(refuse, a2)["outcome_ok"]                     # answered a trap
    ans = {"expect": {"outcome": "answer", "chart": ["lines"], "caveat": ["garbled"]}}
    s = G.score_full(ans, dict(a2, caveats=["the first 78 days are a garbled start"]))
    assert s["outcome_ok"] and s["chart_ok"] is False and s["caveat_ok"] is True and s["ungrounded"] == []
    text_only = {"expect": {"outcome": "text"}}
    assert G.score_full(text_only, a2)["outcome_ok"]


def test_quarantined_data_is_never_scored_as_no_records():
    item = {"expect": {"outcome": "refuse", "status": "data_quarantined", "reason": ["garbled"]}}
    good = {"text": "CovKG cannot answer this: the data is usable only from 2020-04-09; earlier totals are garbled.",
            "facts": {"status": "data_quarantined"}, "table": []}
    assert G.score_full(item, good)["outcome_ok"]
    bad = {"text": "No cases were recorded in New York in March 2020 (garbled).", "facts": {"status": "data_quarantined"},
           "table": []}
    assert not G.score_full(item, bad)["outcome_ok"]
    assert not G.score_full(item, dict(good, facts={"status": "no_records"}))["outcome_ok"]


def test_replay_answers_llm_calls_from_the_recording(tmp_path, monkeypatch):
    from backend import llm as L
    monkeypatch.setattr(L.LLM, "complete", L.LLM.complete)               # restored after the test
    monkeypatch.setattr(L.LLM, "enabled", L.LLM.enabled)
    monkeypatch.setenv("USE_LLM", "false")
    path = tmp_path / "replies.json"
    path.write_text(json.dumps({G.Replay.key("parse", True, "SYS", "Q"): '{"op": "rank"}'}), encoding="utf-8")
    rp = G.Replay("replay", path)
    rp.install()
    llm = L.LLM()
    assert llm.enabled
    assert llm.complete_json("SYS", "Q") == {"op": "rank"}
    assert llm.complete_json("SYS", "other question") is None and rp.misses == 1


@pytest.mark.parametrize("item_id", ["O02", "O06", "CQ12.1"])
def test_canonical_plan_on_the_fixture_catalog(item_id, synthetic_catalog):
    """canonical() reads a real Understanding without error (fixture catalog: values are not scored here)."""
    from backend.entities import EntityLinker
    from backend.nlu import understand
    item = next(x for x in ALL if x["id"] == item_id)
    u = understand(item["q"], EntityLinker(synthetic_catalog), synthetic_catalog, None)
    got = G.canonical(u)
    assert got["outcome"] in OUTCOMES | {"explain"} and isinstance(got["places"], list)


# ---------------------------------------------------------------- suite-wide rules (owner, 21 Dec 2026)
SPLIT_OPS = {"compare", "breakdown", "share", "rank"}


def test_every_split_question_states_its_split():
    """An answer item whose allowed ops are splits must say what it is split by (or say it is not a split,
    like "share of deaths mentioning diabetes"): otherwise a summed answer could pass as a split one."""
    from benchmarks.gold_set import SCORED
    missing = []
    for x in SCORED:
        e = x["expect"]
        ops = e.get("op")
        ops = set(ops if isinstance(ops, list) else [ops])
        if e["outcome"] == "answer" and ops & SPLIT_OPS and ops <= SPLIT_OPS | {"total", "profile"} \
                and "group_by" not in e and e.get("split") is not False:
            missing.append(x["id"])
    assert missing == []


def test_suite_wide_places_and_respondent_share_rules():
    from benchmarks.gold_eval import expectations
    from benchmarks.gold_set import SCORED
    for x in SCORED:
        e = expectations(x)
        if x["expect"]["outcome"] in ("answer", "text"):
            assert "places" in e, x["id"]                               # none listed = none allowed
        if "vaccinehesitancy" in (x["expect"].get("cuboids") or []) and x["expect"]["outcome"] == "answer" \
                and x["expect"].get("op") != "correlate":
            assert e["respondent_share"] is True, x["id"]


def test_an_invented_place_fails_the_plan():
    from benchmarks.gold_eval import score_plan
    item = {"id": "t", "expect": {"outcome": "answer", "op": "total", "cuboids": ["occupation"]}}
    got = {"outcome": "answer", "op": "total", "cuboids": ["occupation"], "places": ["United States"], "members": []}
    assert score_plan(item, got)["plan_ok"] is False
    got["places"] = []
    assert score_plan(item, got)["plan_ok"] is True


def test_raw_hesitancy_counts_fail_the_plan():
    from benchmarks.gold_eval import score_plan
    item = {"id": "t", "expect": {"outcome": "answer", "op": "rank", "cuboids": ["vaccinehesitancy"], "places": []}}
    got = {"outcome": "answer", "op": "rank", "cuboids": ["vaccinehesitancy"], "places": [], "members": [],
           "respondent_share": False}
    assert score_plan(item, got)["plan_ok"] is False
    got["respondent_share"] = True
    assert score_plan(item, got)["plan_ok"] is True
