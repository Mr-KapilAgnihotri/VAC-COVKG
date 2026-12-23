"""
Chat interface (Streamlit), adapted from the prototype.

Run:  streamlit run frontend/app.py

It sends each question to the FastAPI backend (POST /ask). If the backend is not running, it answers
IN-PROCESS by importing the same Assistant, so the demo keeps working either way.
"""
from __future__ import annotations

import sys
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.io as pio
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import config  # noqa: E402

st.set_page_config(page_title="CovKG Analytics Chatbot", page_icon="📊", layout="wide")

# map outlines are served by Streamlit itself (frontend/static/topojson): no CDN needed
PLOTLY_CONFIG = {"topojsonURL": "app/static/topojson/", "displaylogo": False,
                 "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
OP_NAME = {"rank": "ranking", "trend": "trend", "compare": "comparison", "share": "share", "breakdown": "breakdown",
           "profile": "profile", "total": "total", "explain": "explanation", "help": "help"}
VAC, CHAT = "VAC: chart + text", "Chat: text + table"


# --------------------------------------------------------------------------- backend access
@st.cache_resource(show_spinner="Opening the CovKG mirror…")
def local_assistant():
    from backend.main import get_assistant
    return get_assistant()


def api_up() -> bool:
    try:
        return requests.get(f"{config.API_URL}/health", timeout=1.5).ok
    except requests.RequestException:
        return False


def ask(question: str) -> dict:
    """Send the question WITH this chat's session_id, so the backend remembers earlier turns."""
    sid = st.session_state["session_id"]
    if st.session_state.get("mode") == "api":
        try:
            r = requests.post(f"{config.API_URL}/ask", json={"question": question, "session_id": sid}, timeout=300)
            if r.ok:
                return r.json()
            return {"text": f"The API returned an error: {r.json().get('detail', r.text)}", "op": "help"}
        except requests.RequestException:
            st.session_state["mode"] = "local"
    return local_assistant().ask(question, sid).to_dict()


def recompute(ticket: dict) -> dict:
    """The answer's numbers worked out again from the raw records (on demand)."""
    if st.session_state.get("mode") == "api":
        r = requests.post(f"{config.API_URL}/verify", json=ticket, timeout=900)
        r.raise_for_status()
        return r.json()
    from backend.verify import verify
    bot = local_assistant()
    return verify(ticket["plans"], ticket["data"], bot.store, bot.cat)


def reset_memory() -> None:
    sid = st.session_state.get("session_id")
    if sid:
        if st.session_state.get("mode") == "api":
            try:
                requests.post(f"{config.API_URL}/reset", json={"session_id": sid}, timeout=5)
            except requests.RequestException:
                pass
        else:
            local_assistant().memory.reset(sid)
    st.session_state["session_id"] = uuid.uuid4().hex


def status() -> dict:
    if st.session_state.get("mode") == "api":
        try:
            return requests.get(f"{config.API_URL}/health", timeout=3).json()
        except requests.RequestException:
            pass
    from backend.main import system_status
    local_assistant()
    return system_status()


if "mode" not in st.session_state:
    st.session_state["mode"] = "api" if api_up() else "local"
st.session_state.setdefault("history", [])
st.session_state.setdefault("session_id", uuid.uuid4().hex)       # one conversation = one memory


# --------------------------------------------------------------------------- timestamps
def stamp(iso: str | None) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%d %b %Y, %H:%M:%S")
    except (TypeError, ValueError):
        return ""


def took(a: dict) -> str:
    try:
        s = (datetime.fromisoformat(a["answered_at"]) - datetime.fromisoformat(a["asked_at"])).total_seconds()
        return f" · answered in {s:.1f} s"
    except (KeyError, TypeError, ValueError):
        return ""


# --------------------------------------------------------------------------- sources and verification
def render_sources(a: dict, key: str) -> None:
    """Always visible: which data, how old, which period, how the number was made. No IRIs, no SPARQL."""
    from backend import provenance as pv
    p = a.get("provenance") or {}
    if not p.get("sources"):
        return
    with st.container(border=True):
        if p.get("understood_as"):
            st.markdown(f"**Understood as:** {p['understood_as']}")
        st.markdown("**Sources**  \n" + "  \n".join(pv.summary_lines(p)))
        if pv.formula_line(p):
            st.markdown(f"**How it was calculated:** {pv.formula_line(p)}")
        if a.get("table"):
            st.download_button("⬇ Data (CSV)", pd.DataFrame(a["table"]).to_csv(index=False).encode("utf-8-sig"),
                               file_name="covkg-answer.csv", mime="text/csv", key=f"csv-{key}")


def render_verify(a: dict, key: str) -> None:
    from backend import provenance as pv
    p = a.get("provenance") or {}
    if not p:
        return
    for c in p.get("checks", []):
        st.markdown(("✅ " if c["passed"] else "⚠ ") + c["name"] + (f" ({c['detail']})" if c["detail"] else ""))
    if p.get("verify"):
        if st.button("Recompute from the raw records", key=f"verify-{key}",
                     help="A second, separate calculation. Seconds for a region; a few minutes for the whole US."):
            with st.spinner("Reading the raw records and calculating again…"):
                try:
                    st.session_state[f"verified-{a.get('answered_at')}"] = recompute(p["verify"])
                except Exception as exc:  # noqa: BLE001  a failed check is reported, never shown as a pass
                    st.error(f"The recomputation could not run: {str(exc)[:200]}")
        v = st.session_state.get(f"verified-{a.get('answered_at')}")
        if v:
            from backend.verify import result_lines
            (st.success if v["matched"] else st.warning)("  \n".join(result_lines(v)))
            sample = [{"region": s["region"], "time": s["time"], "used": s["used"],
                       "values on the record": ", ".join(f"{x:,.0f}" for x in s["values"]), "record": s["record"]}
                      for r in v["results"] for s in r["sample"]]
            if sample:
                st.caption("Sample of the records behind the answer")
                st.dataframe(pd.DataFrame(sample), use_container_width=True, hide_index=True)
    if p.get("calculations"):
        st.markdown("##### Calculation")
        st.markdown("\n".join("- " + pv.calculation_line(c) for c in p["calculations"]))
    if p.get("method"):
        st.markdown("##### How the counts were made")
        st.markdown("\n".join("- " + m["text"] for m in p["method"]))
    for r in p.get("rules", []):
        st.markdown(f"**{r['title']}** ({r['data_set']}): {r['why']}")
    if p.get("left_out"):
        st.markdown("**Not included:** " + " ".join(x if x.endswith(".") else x + "." for x in p["left_out"]))
    if p.get("entities"):
        st.markdown("##### Matched names and outside links")
        st.dataframe(pd.DataFrame([{"name": e["name"], "kind": e["level"], "used as": e["role"],
                                    "Wikidata": e["links"].get("wikidata"), "GeoNames": e["links"].get("geonames"),
                                    "ESCO": e["links"].get("esco"), "CovKG IRI": e["iri"]} for e in p["entities"]]),
                     use_container_width=True, hide_index=True,
                     column_config={c: st.column_config.LinkColumn(c) for c in ("Wikidata", "GeoNames", "ESCO")})
        if any(not e["links"] for e in p["entities"]):
            st.caption("An empty link means CovKG gives none for that member (diseases, race, weather, place of death, "
                       "urbanicity and survey answers have none).")
    covkg = [s for s in p["sources"] if s["kind"] == "covkg"]
    if covkg:
        st.markdown("##### Data files")
        st.dataframe(pd.DataFrame([{"source": s["id"], "file": s["dump_file"], "named graph": s["named_graph"],
                                    "published": s["dump_date"], "SHA-256": s["sha256"]} for s in covkg]),
                     use_container_width=True, hide_index=True)
    st.caption(f"Paper: {p['references']['paper']} · query templates {p['execution']['templates']} · "
               f"{p['execution']['engine_text']}")
    import json
    st.download_button("⬇ Full provenance (JSON)", json.dumps(p, indent=1, ensure_ascii=False).encode("utf-8"),
                       file_name="covkg-provenance.json", mime="application/json", key=f"prov-{key}")


# --------------------------------------------------------------------------- one answer
def render_answer(a: dict, key: str) -> None:
    if a.get("followup"):
        st.caption("↪ " + a["followup"])
    badges = [f":blue-badge[{OP_NAME.get(a.get('op'), a.get('op', ''))}]"]
    if a.get("source"):
        badges.append(":violet-badge[SPARQL · " + ("local mirror" if a["source"] == "mirror" else "remote endpoint") + "]")
    if a.get("cached"):
        badges.append(":green-badge[from cache]")
    if a.get("narration_source") == "llm":
        badges.append(":orange-badge[text by LLM, numbers checked]")
    st.markdown(" ".join(badges))
    st.markdown(a.get("text", ""))
    for c in a.get("caveats", []) + a.get("notes", []):
        st.caption("⚠ " + c)
    chat_mode = st.session_state.get("ui_mode", VAC) == CHAT
    if a.get("chart") and not chat_mode:
        st.plotly_chart(pio.from_json(a["chart"]), use_container_width=True, theme="streamlit",
                        config=PLOTLY_CONFIG, key=f"chart-{key}")
    if a.get("table"):
        if chat_mode:                                # Chat: the exact numbers, right under the answer
            st.dataframe(pd.DataFrame(a["table"]), use_container_width=True, hide_index=True)
        else:
            with st.expander("Data behind the chart"):
                st.dataframe(pd.DataFrame(a["table"]), use_container_width=True, hide_index=True)
    render_sources(a, key)
    if a.get("sparql") or a.get("plans"):
        checked = st.session_state.get(f"verify-{key}") or f"verified-{a.get('answered_at')}" in st.session_state
        with st.expander("Verify this answer: calculation, records, links and SPARQL", expanded=bool(checked)):
            render_verify(a, key)
            st.markdown("##### How it was answered")
            st.markdown(f"**Understood by** {'the LLM (validated)' if a.get('nlu_source') == 'llm' else 'rules'}"
                        f" · **text by** {'the LLM, numbers checked against the facts' if a.get('narration_source') == 'llm' else 'template'}"
                        f" · **query time** {a.get('query_seconds', 0):.2f} s" + (" (cache)" if a.get("cached") else ""))
            purposes = (a.get("provenance") or {}).get("queries") or []
            for i, q in enumerate(a.get("sparql", []), 1):
                why = purposes[i - 1] if i <= len(purposes) else None
                st.markdown(f"**SPARQL {i}**" + (f" · source [{why['source']}] · {why['purpose']}" if why else ""))
                st.code(q, language="sparql")
            with st.popover("Plan (JSON)"):
                st.json(a.get("plans", []))
    if a.get("answered_at"):
        st.caption(f"🕒 answered {stamp(a['answered_at'])}{took(a)}")


# --------------------------------------------------------------------------- PDF export
def prepare_pdf() -> None:
    from backend.main import report_meta
    from backend.report import build_pdf
    if st.session_state.get("mode") == "api":
        try:
            meta = report_meta()
        except Exception:  # noqa: BLE001
            meta = {}
    else:
        local_assistant()
        meta = report_meta()
    turns = [t["a"] | {"question": t["q"]} for t in st.session_state["history"]]
    pdf, stats = build_pdf(turns, meta, render_charts=st.session_state.get("ui_mode", VAC) == VAC)
    st.session_state["pdf"] = {"bytes": pdf, "stats": stats, "n": len(turns),
                               "name": f"covkg-chatbot-{datetime.now():%Y%m%d-%H%M}.pdf"}


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("📊 CovKG Chatbot")
    st.caption("COVID-19 cases and deaths, 2020 to 2022, from the CovKG knowledge graph (SPARQL)")
    st.radio("Version", (VAC, CHAT), key="ui_mode", horizontal=False,
             help="Same engine and same numbers in both: VAC draws a chart, Chat shows the data table instead.")
    side_export = st.container()
    st.divider()
    s = status()
    store, llm = s.get("store", {}), s.get("llm", {})
    st.markdown(f"**Running from:** {'FastAPI backend' if st.session_state['mode'] == 'api' else 'in-process'}")
    st.markdown("**Data:** " + ("local mirror" if store.get("backend") == "mirror" else "remote endpoint")
                + (f" · {store['mirror_triples']:,} triples" if store.get("mirror_triples") else ""))
    if store.get("cache"):
        st.caption(f"Result cache: {store['cache']['entries']} queries, {store['cache']['seconds_saved']} s saved")
    st.markdown(f"**LLM:** {llm.get('provider')} · {llm.get('model_parse')} ✅" if llm.get("enabled")
                else "**LLM:** off · rules and templates")
    if llm.get("last_error"):
        st.caption(f"Last LLM error: {llm['last_error'][:160]}")
    st.divider()
    from backend.main import EXAMPLES
    for group, qs in EXAMPLES.items():
        st.markdown(f"**{group}**")
        for q in qs:
            if st.button(q, key=f"ex-{q}", use_container_width=True):
                st.session_state["pending"] = q
    st.divider()
    if st.button("New topic (clear conversation and memory)", use_container_width=True):
        st.session_state["history"] = []
        st.session_state.pop("pdf", None)
        reset_memory()
        st.rerun()

# --------------------------------------------------------------------------- what the data holds
@st.cache_data(show_spinner=False)
def data_coverage() -> dict:
    from backend.catalog import get_catalog
    from backend.coverage import summary
    return summary(get_catalog())


def coverage_panel() -> None:
    """Which countries each data set holds, for which period: read from the catalog, which is generated
    from the data itself. A map in VAC mode, tables in both."""
    cov = data_coverage()
    m = pd.DataFrame(cov["matrix"])
    st.markdown(f"CovKG holds data for **{len(m)} countries**, but every data set covers only some of them. "
                "Questions about other countries are answered with what *is* available, and say so.")
    if st.session_state.get("ui_mode", VAC) == VAC and not m.empty:
        import plotly.express as px
        fig = px.choropleth(m, locations="country", locationmode="country names", color="data sets",
                            hover_name="country", hover_data={c: True for c in m.columns if c not in ("country",)},
                            color_continuous_scale="Blues", range_color=(0, int(m["data sets"].max())))
        fig.update_geos(showcountries=True, countrycolor="rgba(128,128,128,0.5)", showcoastlines=False,
                        showland=True, landcolor="rgba(128,128,128,0.12)", bgcolor="rgba(0,0,0,0)",
                        showframe=False, projection_type="natural earth", projection_scale=1,
                        center=dict(lon=15, lat=20), projection_rotation=dict(lon=15, lat=0, roll=0))
        fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0),
                          coloraxis_colorbar=dict(title="data sets"))
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG, key="coverage-world-map")
    st.markdown("**Countries × data sets** (cases / deaths held)")
    st.dataframe(m.drop(columns=["data sets"]), use_container_width=True, hide_index=True)
    st.markdown("**Per data set:** period, geography and what it is split by")
    st.dataframe(pd.DataFrame(cov["rows"]).drop(columns=["key"]), use_container_width=True, hide_index=True)
    comb = pd.DataFrame(cov["combinations"])
    ok = comb[comb["possible"]] if not comb.empty else comb
    st.markdown("**Combining data sets.** Weather, air quality and urbanicity describe a region on a day, so they "
                "can filter another daily data set by the same region and day "
                "(e.g. *cases among engineers in Slovakia on hot days*). Monthly or yearly data cannot be matched to days.")
    if not ok.empty:
        st.dataframe(ok[["data set", "condition from", "countries"]], use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- main chat
title_col, export_col = st.columns([4, 1], vertical_alignment="bottom")
title_col.title("Ask about COVID-19 in the CovKG knowledge graph")
top_export = export_col.container()
with st.expander("🌍 Which countries are in the data?", expanded=not st.session_state["history"]):
    coverage_panel()
if not st.session_state["history"]:
    st.info("Ask in plain English, e.g. *\"Top 10 German states by cases in 2021\"* or "
            "*\"Monthly cases in India in 2021\"*. Examples are in the sidebar. "
            "A first question over a whole country can take a minute; repeats come from the cache.")

for i, turn in enumerate(st.session_state["history"]):
    with st.chat_message("user"):
        st.markdown(turn["q"])
        if turn["a"].get("asked_at"):
            st.caption(f"🕒 asked {stamp(turn['a']['asked_at'])}")
    with st.chat_message("assistant"):
        render_answer(turn["a"], str(i))

question = st.chat_input("Ask a question about the data…")
question = question or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Understanding → querying the knowledge graph → charting → explaining…"):
            answer = ask(question)
        render_answer(answer, str(len(st.session_state["history"])))
    st.session_state["history"].append({"q": question, "a": answer})


def export_controls(where: str) -> None:
    n = len(st.session_state["history"])
    if st.button("📄 Export to PDF", key=f"pdf-make-{where}", use_container_width=True, type="primary",
                 disabled=n == 0, help="Save this conversation, with its charts, as a PDF"):
        with st.spinner("Drawing the charts and building the PDF…"):
            prepare_pdf()
    pdf = st.session_state.get("pdf")
    if pdf and pdf["n"] == n:
        st.download_button("⬇ Download PDF", pdf["bytes"], file_name=pdf["name"], key=f"pdf-get-{where}",
                           mime="application/pdf", use_container_width=True)
        s_ = pdf["stats"]
        st.caption(f"{n} question{'s' if n != 1 else ''} · {s_['images']} of {s_['charts']} charts as images")
        if s_["image_errors"]:
            st.caption("Some charts could not be drawn: " + s_["image_errors"][0][:150])
    elif n == 0:
        st.caption("Ask a question first, then export.")


with top_export:
    export_controls("top")
with side_export:
    export_controls("side")
