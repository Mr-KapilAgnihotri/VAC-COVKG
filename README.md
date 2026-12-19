# CovKG Analytics Chatbot

Ask a question about COVID-19 in plain English, get **a chart and an explanation**.
The data is the **CovKG knowledge graph** (Deb Nath et al., _CovKG_, IJIMDI 5 (2025) 100325): 43.8 million
RDF triples in nine QB4OLAP cuboids (cases, deaths, weather, air pollution, urbanicity, vaccine hesitancy,
comorbidity, ethnicity, place of death, occupation), 2020 to 2022, queried with **SPARQL**.

```
"Top 10 German states by cases in 2021"      -> ranking, bar chart, "Bavaria had the most new cases ..."
"their trend"                               -> the same 10 states as monthly lines (a follow-up)
"Where was it worst in Europe? Show a map"  -> world map of new cases by country
"What share of US deaths happened in nursing homes?" -> 15.0 % of 895,877, by place of death
```

## How it works (one paragraph)

The question is read by **rules** (entity linker + keyword rules) and, optionally, an **LLM that only fills
gaps**; the result is a validated **CubePlan**. **Templates** turn the plan into SPARQL (the LLM never writes
queries), which runs on a **local mirror** of CovKG (pyoxigraph; the public endpoint is gone) behind a result
cache. Python computes every number (**facts**); the LLM may phrase them, but any number not in the facts sends
the answer back to a template. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Why the data needed so much
care: [docs/data_findings.md](docs/data_findings.md). Viva preparation: [docs/VIVA.md](docs/VIVA.md).

## Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # then fill in a key if you want the LLM (optional)
```

### Build the database (once, ~5.8 GB download, ~3 min load)

```powershell
python -m mirror.build --download      # fetch the Turtle dumps (resumable), load, check against the paper
python -m backend.schema_sync           # generate data/catalog.json + data/member_index.json (~25 s)
```

`mirror.build` exits with an error unless the counts match the paper's Table 5
(spatiotemporal 2.32 M observations, weather 1.34 M, urbanicity 1.57 M, 43.75 M triples).

### Run

```powershell
streamlit run frontend/app.py           # the chat UI (works on its own, in-process)
uvicorn backend.main:app --reload       # optional REST API; the UI uses it when it is running (/docs)
python tools\sparql_server.py           # optional: the mirror as a SPARQL endpoint on 127.0.0.1:7878
```

First questions over a whole country can take about a minute; every repeat comes from the cache in milliseconds.

### Test and measure

```powershell
python -m pytest -q                     # ~195 tests, offline: no network, no LLM, tiny Turtle fixtures
python benchmarks\run_benchmark.py      # mirror vs HTTP endpoint vs cache -> benchmarks/results.md
```

## Settings (`.env`, see `.env.example`)

| Variable                               | Meaning                                                     |
| -------------------------------------- | ----------------------------------------------------------- |
| `USE_LLM`                              | `false` = rules and templates only (fully offline)          |
| `LLM_PROVIDER`                         | `groq` (free tier) or `anthropic`                           |
| `GROQ_API_KEY`, `ANTHROPIC_API_KEY`    | keys; never printed, never sent anywhere but the provider   |
| `LLM_MODEL_PARSE`, `LLM_MODEL_NARRATE` | e.g. `claude-haiku-4-5` (or the cheaper `claude-haiku-5-5`) |
| `STORE_BACKEND`                        | `local` (the mirror) or `remote` (+ `SPARQL_ENDPOINT`)      |
| `STORE_CACHE`, `QUERY_TIMEOUT`         | result cache file (or `off`), seconds per query             |

## Layout

| Folder                                                        | What                                                                                            |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| `mirror/`                                                     | download the dumps, load them (one named graph per cuboid), check against the paper, probe      |
| `store/`                                                      | SPARQL engine: local mirror or remote endpoint, SQLite result cache, typed DataFrames, timeouts |
| `backend/schema_sync.py`                                      | generates the catalog from the graph (cuboids, levels, roll-ups, measure semantics, layouts)    |
| `backend/entities.py`, `nlu.py`, `followup.py`, `memory.py`   | understanding questions and conversations                                                       |
| `backend/llm.py`                                              | the optional LLM (Groq / Anthropic), answer cache, prompt caching                               |
| `backend/query_builder.py`                                    | CubePlan -> SPARQL templates -> DataFrame (the heart of correctness)                            |
| `backend/narrator.py`, `explain.py`, `charts.py`, `answer.py` | facts, grounded text, charts, orchestration                                                     |
| `backend/main.py`, `frontend/app.py`, `backend/report.py`     | REST API, Streamlit UI, PDF export                                                              |
| `tests/`                                                      | offline tests; `fixtures/` holds the real CovKG schema and small synthetic cuboids              |
| `benchmarks/`                                                 | the backend benchmark and its results                                                           |
| `docs/`                                                       | architecture, data findings, viva notes, a sample PDF report                                    |
