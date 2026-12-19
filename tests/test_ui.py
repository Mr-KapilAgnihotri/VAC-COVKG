"""Phase 6: charts, the API, the PDF report. Offline (synthetic cube; chart images are not rendered)."""
import io

import plotly.io as pio
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def bot(synthetic, synthetic_catalog):
    from backend.answer import Assistant
    return Assistant(synthetic[0], synthetic_catalog)


@pytest.mark.parametrize("q,kind,trace", [
    ("Top countries by cases", "bar", "bar"),
    ("Share of cases by country", "donut", "pie"),
    ("Cases in Italy over time", "lines", "scatter"),
    ("Germany vs Italy over time", "lines", "scatter"),
    ("Cases by hesitancy score", "bar", "bar"),
])
def test_chart_follows_the_question(bot, q, kind, trace):
    a = bot.ask(q, None)
    assert a.chart_kind == kind and a.table
    fig = pio.from_json(a.chart)
    assert fig.data[0].type == trace and fig.layout.title.text == a.chart_title


def test_a_where_question_by_country_gets_a_map(bot, synthetic, synthetic_catalog, monkeypatch):
    from backend import charts
    plans = [{"measure": "Confirmed", "group_by": "country", "time": {"grain": None}}]
    data = [[{"group": c, "value": v} for c, v in (("Germany", 3.0), ("Italy", 5.0), ("India", 9.0))]]
    chart, table, kind = charts.build("rank", plans, data, "Where were cases highest? Show a map", "t")
    assert kind == "map" and pio.from_json(chart).data[0].type == "choropleth"
    _, _, kind2 = charts.build("rank", plans, data, "Top countries", "t")
    assert kind2 == "bar"


def test_lines_have_one_trace_per_place_and_dates_on_x(bot):
    a = bot.ask("Germany vs Italy over time in January 2020", None)
    fig = pio.from_json(a.chart)
    assert sorted(t.name for t in fig.data) == ["Germany", "Italy"]
    assert str(fig.data[0].x[0]).startswith("2020-01-01")


def test_a_highlighted_member_is_coloured(bot):
    a = bot.ask("What share of deaths happened in hospitals?", None)
    fig = pio.from_json(a.chart)
    colors = dict(zip(fig.data[0].y, fig.data[0].marker.color))
    assert colors["Inpatient"] != colors["Nursing home"]


def test_answers_serialise_to_plain_json(bot):
    import json
    d = bot.ask("Cases in Italy over time", "j").to_dict()
    json.dumps(d)
    assert d["asked_at"] and d["answered_at"] and d["chart"]


# ---------- API ----------

@pytest.fixture
def client(bot, monkeypatch):
    from backend import main
    monkeypatch.setattr(main, "get_assistant", lambda: bot)
    with TestClient(main.app) as c:
        yield c


def test_api_ask_followup_reset(client):
    r = client.post("/ask", json={"question": "Top countries by cases"}).json()
    sid = r["session_id"]
    assert r["op"] == "rank" and r["chart"] and r["sparql"]
    r2 = client.post("/ask", json={"question": "and deaths?", "session_id": sid}).json()
    assert r2["followup"] and r2["plans"][0]["measure"] == "Deaths"
    assert client.post("/reset", json={"session_id": sid}).json()["reset"] is True
    r3 = client.post("/ask", json={"question": "and deaths?", "session_id": sid}).json()
    assert not r3["followup"]


def test_api_health_never_shows_a_key(client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret-test-value")
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["store"]["backend"] == "mirror"
    assert "secret-test-value" not in str(h)


def test_api_validation_and_examples(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert "Rankings" in client.get("/examples").json()


# ---------- PDF ----------

def test_pdf_holds_every_question_its_notes_and_sparql(bot):
    from pypdf import PdfReader

    from backend.report import build_pdf
    turns = [bot.ask(q, "p").to_dict() for q in ("Top countries by deaths", "Cases in Italy over time")]
    pdf, stats = build_pdf(turns, {"store": "local mirror", "llm": "off"}, render_charts=False)
    text = "".join(p.extract_text() for p in PdfReader(io.BytesIO(pdf)).pages)
    assert stats == {"turns": 2, "charts": 2, "images": 0, "image_errors": []}
    for needle in ("Top countries by deaths", "Cases in Italy over time", "SPARQL", "GRAPH",
                   "holds no deaths for", "SPARQL (local mirror)"):
        assert needle in text, needle


def test_pdf_via_api(client, monkeypatch):
    from backend import report
    turns = [client.post("/ask", json={"question": "Top countries by cases"}).json()]
    orig = report.build_pdf
    monkeypatch.setattr(report, "build_pdf", lambda t, m: orig(t, m, render_charts=False))   # no Chrome in tests
    r = client.post("/report", json={"turns": turns, "title": "Test report"})
    assert r.status_code == 200 and r.content[:4] == b"%PDF" and r.headers["x-charts"] == "1"


def test_compact_sparql_is_shorter_and_still_parses(bot, synthetic):
    from backend.report import compact_sparql
    q = bot.ask("Top countries by cases", None).sparql[0]
    c = compact_sparql(q)
    assert len(c) < 0.8 * len(q) and "cp:Confirmed" in c and c.startswith("PREFIX cp:")
    raw = synthetic[0].engine.run(c)[0]                       # the compact form runs and gives the same rows
    assert len(raw.rows) == len(synthetic[0].engine.run(q)[0].rows)
