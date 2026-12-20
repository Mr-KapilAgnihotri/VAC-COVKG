"""Phase 0 (docs/DESIGN_V2.md §2.4, §2.6): answers after the data-quality audit, on a synthetic cube that carries
the traps found in the real CovKG data. Expected values are written out from the fixture, never computed by the
code under test."""
import pytest

from backend import query_builder as qb
from conftest import (COMORBIDITY_TOTALS, DAYS, ENGINEER_CASES, PLACE_OF_DEATH_TOTAL, SPIKE_DAY, daily)


@pytest.fixture(scope="module")
def bot(audited):
    from backend.answer import Assistant
    store, cat = audited
    return Assistant(store, cat)


def test_the_audit_reports_what_it_found(audited):
    dq = audited[1].data["data_quality"]
    assert dq["multiplicity"]["comorbidity"]["Deaths"]["rule"] == "max_is_total"
    core = dq["multiplicity"]["spatiotemporal"]["Confirmed"]
    assert core["rule"] == "contaminated" and core["resolved"] == 1 and core["countries"] == ["Germany"]
    assert dq["running_totals"]["spatiotemporal"]["Confirmed"]["Italy"]["quarantined"] == 1
    assert dq["overlap"]["comorbidity"]["diseaseSubtype"]["overlapping"]


# R1: a record holding a total and its parts --------------------------------------------------------------
def test_a_record_counts_once_with_its_total(audited):
    store, cat = audited
    r = qb.execute(qb.CubePlan(op="breakdown", cuboid="comorbidity", measure="Deaths", group_by="diseaseSubtype"),
                   store, cat)
    assert dict(zip(r.df["group"], r.df["value"])) == COMORBIDITY_TOTALS   # not 90 for diabetes (20+25+45)


# R1: a value copied from the occupation data -------------------------------------------------------------
def test_a_contaminating_value_is_dropped(audited):
    store, cat = audited
    r = qb.execute(qb.CubePlan(op="rank", group_by="country", filters={"country": ["Germany"]}), store, cat)
    assert r.df["value"].tolist() == [sum(daily(i) for i in range(1, DAYS + 1))]   # not + ENGINEER_CASES[2]


# R3: a garbled day in a running total --------------------------------------------------------------------
def test_a_garbled_running_total_day_is_quarantined(audited):
    store, cat = audited
    whole = qb.execute(qb.CubePlan(op="rank", group_by="country", filters={"country": ["Italy"]}), store, cat)
    assert whole.df["value"].tolist() == [2 * sum(daily(i) for i in range(1, DAYS + 1))]
    # a window ending ON the garbled day: its latest clean value is the day before, never 99,999
    upto = qb.execute(qb.CubePlan(op="rank", group_by="country", filters={"country": ["Italy"]},
                                  time=qb.TimeSpec("2020-01-01", f"2020-01-{SPIKE_DAY:02d}")), store, cat)
    assert upto.df["value"].tolist() == [2 * sum(daily(i) for i in range(1, SPIKE_DAY))]
    trend = qb.execute(qb.CubePlan(op="trend", filters={"country": ["Italy"]}, time=qb.TimeSpec(grain="day")), store, cat)
    assert trend.df["value"].max() < 99_999 and (trend.df["value"] >= 0).all()


# overlapping conditions -----------------------------------------------------------------------------------
def test_conditions_are_mentions_with_shares_of_all_deaths(bot):
    a = bot.ask("Deaths by comorbidity in January 2020", None)
    rows = {r["name"]: r for r in a.table}
    assert {n: r["value"] for n, r in rows.items()} == COMORBIDITY_TOTALS
    for n, total in COMORBIDITY_TOTALS.items():
        assert rows[n]["share"] == round(total / PLACE_OF_DEATH_TOTAL * 100, 2)
    assert sum(r["share"] for r in rows.values()) > 100                    # mentions overlap
    assert "more than 100%" in a.text and "must not be added" in a.text
    assert a.chart_kind == "bar"                                            # never a donut of overlapping parts
    assert any(c.startswith("these are death certificates MENTIONING") for c in a.caveats)   # whatever the narrator says


def test_conditions_are_never_added_together(bot):
    a = bot.ask("How many deaths with comorbidities were there in January 2020?", None)
    assert sum(COMORBIDITY_TOTALS.values()) not in [a.facts.get("total")]
    assert a.op == "breakdown" and any("never added together" in n for n in a.notes)


def test_one_condition_is_its_own_count(bot):
    a = bot.ask("How many deaths with diabetes in Bavaria in January 2020?", None)
    assert a.facts["total"] == COMORBIDITY_TOTALS["Diabetes"]


def test_a_quarantine_for_cases_leaves_the_same_records_deaths_alone(audited):
    store, cat = audited
    # Roma's day SPIKE_DAY holds a garbled CASE total; its death total (SPIKE_DAY // 2) is sound and must count
    upto = qb.execute(qb.CubePlan(op="rank", measure="Deaths", group_by="country", filters={"country": ["Italy"]},
                                  time=qb.TimeSpec("2020-01-01", f"2020-01-{SPIKE_DAY:02d}")), store, cat)
    assert upto.df["value"].tolist() == [SPIKE_DAY // 2]


def test_answers_say_what_the_rules_changed(audited):
    store, cat = audited
    co = qb.execute(qb.CubePlan(op="breakdown", cuboid="comorbidity", measure="Deaths", group_by="diseaseSubtype"),
                    store, cat)
    assert any("all-ages figure (the largest) was used" in c for c in co.caveats)
    de = qb.execute(qb.CubePlan(op="rank", group_by="country", filters={"country": ["Germany"]}), store, cat)
    assert any(c.startswith("Germany: 1 record between") and "copied from the occupation data" in c for c in de.caveats)
    it = qb.execute(qb.CubePlan(op="rank", group_by="country", filters={"country": ["Italy"]}), store, cat)
    assert any(c.startswith("Italy: 1 region-days where the running total of cases falls") for c in it.caveats)
    quiet = qb.execute(qb.CubePlan(op="rank", group_by="country", filters={"country": ["Italy"]},
                                   time=qb.TimeSpec("2020-01-10", "2020-01-20")), store, cat)
    assert not any("running total" in c for c in quiet.caveats)        # the window does not meet the set-aside day


def test_an_empty_window_inside_a_garbled_start_is_data_quarantined_not_no_records():
    """NY, March 2020: the US case series before 2020-04-09 was set aside (phase 0, F13). The answer must say the
    data is unusable (facts status data_quarantined), never "No cases were recorded"."""
    from types import SimpleNamespace
    from backend import query_builder as qb
    from backend.answer import _nothing
    cat = SimpleNamespace(usable_from=lambda cub, m, c: "2020-04-09" if c == "United States" else None)
    p = qb.CubePlan(op="total", measure="Confirmed", time=qb.TimeSpec(start="2020-03-01", end="2020-03-31"))
    facts = {}
    text = _nothing("cases", " in New York", "In March 2020", p, cat, ["United States"], facts)
    assert facts["status"] == "data_quarantined" and facts["usable_from"] == {"United States": "2020-04-09"}
    assert "No cases were recorded" not in text and "usable only from 2020-04-09" in text and "not zero" in text
    facts = {}
    text = _nothing("cases", " in Bavaria", "In March 2020", p, cat, ["Germany"], facts)
    assert facts["status"] == "no_records" and text.startswith("No cases were recorded")
