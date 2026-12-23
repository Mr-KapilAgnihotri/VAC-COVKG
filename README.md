# CovKG Analytics Chatbot

Ask a question about COVID-19 in plain English. The chatbot answers with **a chart, a table and a short explanation**, and every number comes from the data, never from the AI.

The data is the **CovKG knowledge graph** (Deb Nath et al., *CovKG*, IJIMDI 5 (2025) 100325). It holds 43.8 million RDF facts in nine data sets covering 2020 to 2022: cases and deaths, weather, air pollution, urbanicity, occupation, comorbidity, race and ethnicity, place of death, and vaccine hesitancy. The chatbot queries it with **SPARQL**.

| You ask | You get |
|---|---|
| *Which district had the most confirmed cases on January 1, 2021 in Bangladesh, and what is its population?* | Dhaka: 265 new cases and its population, as a bar chart |
| *How many confirmed cases are in urban areas compared to rural areas in the United States?* | Two bars: 9,723,606 metropolitan and 4,666,599 non-metropolitan |
| *Which countries have the strongest vaccine hesitancy for vaccines available after one year?* | Share of survey respondents: Germany 13.0%, Denmark 11.1%, the Netherlands 10.7% |
| *What is the total number of confirmed cases in medical professions?* | 124 cases (Slovakia), with a note on why Turkey and the US can't answer it |
| *How many engineers died in the US in 2020 on hot days?* | A refusal that explains why: US occupation deaths are recorded per year, and US weather has no temperature |

Every answer shows its **sources** (data set, date, period, formula) and can be **recomputed from the raw records** with one click.

A plain-English guide to the whole project, with a workflow diagram, is in [docs/how_it_works.html](docs/how_it_works.html).

## How it works

```
question ─► understand ─► check ─► build query ─► run query ─► compute ─► chart ─► explain ─► answer
            (Claude Haiku  (names,   (SPARQL       (local copy  (Python:   (Plotly)  (AI text,
             fills a plan   coverage, templates)    or endpoint, totals,             numbers
             form; rules    refusals)               cached)      shares)              checked)
             if no AI)
```

1. **Understand.** Claude Haiku 5.5 fills in a plan form: intent, data sets, measure, places, categories, dates and grouping. The form uses Anthropic's structured outputs, and its schema is generated from the data catalog. Groq is the backup, and keyword rules take over when no AI is available.
2. **Check.** Names are matched to real CovKG members, and the plan is checked against the catalog: does this country have this measure, in this period, at this level of detail? If any part of the question cannot be applied, the chatbot **refuses and says why**. It never quietly drops a filter.
3. **Query.** Fixed templates turn the plan into SPARQL. The AI never writes queries.
4. **Compute and explain.** Python computes every number. The AI may phrase the explanation, but any number not found in the computed facts sends the answer back to a fixed template.
5. **Show the evidence.** Code, not the AI, attaches the sources, formulas, matched CovKG members and SPARQL. *Verify this answer* recomputes the numbers by a second, separate route.

### Data quality

CovKG has traps, and the build step finds and handles them:
- garbled running totals (the US until 8 April 2020) are set aside and reported as missing, never as zero;
- records repeated across graphs are counted once;
- overlapping comorbidity counts are never added up into a number of people;
- the US data ends on 10 June 2021.

See [docs/data_findings.md](docs/data_findings.md).

## Setup (Windows PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

The AI is optional. To use it, put your own key in `.env`. Never commit that file; git already ignores it.

### Build the local database (once)

No public SPARQL endpoint serves CovKG today, so the chatbot queries a local copy. These two commands build it:

```powershell
python -m mirror.build --download
python -m backend.schema_sync
```

- `mirror.build` downloads the CovKG Turtle files (about 5 to 6 GB, resumable) and loads them into pyoxigraph. It checks the result against the paper's Table 5 and stops with an error if the counts differ.
- `python -m mirror.fingerprint` refreshes the dump checksums and outside links that answers cite. Run it only if you rebuild from newer dumps.
- `schema_sync` writes `data/catalog.json` and `data/member_index.json`, the description of what data exists. It takes about 25 seconds.

## Run

```powershell
streamlit run frontend/app.py
```

That opens the chat page. It works on its own; nothing else needs to be running.

Optional extras:

```powershell
uvicorn backend.main:app --reload
python tools\sparql_server.py --port 7878
```

- The first command starts the REST API, with docs at `http://127.0.0.1:8000/docs`.
- The second serves the local copy as a SPARQL endpoint at `http://127.0.0.1:7878/sparql`. Set `STORE_BACKEND=remote` and `SPARQL_ENDPOINT` to that address to run the chatbot over HTTP.

The first question over a whole country can take about a minute. Repeats come from the cache in milliseconds.

## Test

```powershell
python -m pytest -q
python -m pytest -m realdata -q
python -m benchmarks.gold_eval plan --llm replay
```

| Command | What it checks |
|---|---|
| `pytest -q` | 345 offline tests on small fixture data, with no network and no AI |
| `pytest -m realdata` | 34 checks against the real data: 21 compare answers with hand-written SPARQL, 13 trace and recompute every number (about 3 minutes) |
| `gold_eval plan --llm replay` | scores how well 105 gold questions are understood, using recorded AI replies (no cost) |

Use `--llm record` to call the AI for real; a full run costs a few cents. `gold_eval full` scores complete answers, and `gold_eval report` writes the report.

## Settings (`.env`)

| Variable | Meaning |
|---|---|
| `USE_LLM` | `false` = rules and templates only, fully offline |
| `LLM_PROVIDERS` | AI providers in order of use, default `anthropic,groq` |
| `ANTHROPIC_API_KEY`, `GROQ_API_KEY` | your keys; the code reports only whether a key is present, never its value |
| `ANTHROPIC_MODEL_PARSE`, `ANTHROPIC_MODEL_NARRATE` | models for understanding and for explanations, default `claude-haiku-5-5` |
| `GROQ_MODEL_PARSE`, `GROQ_MODEL_NARRATE` | backup models, default `openai/gpt-oss-120b` |
| `LLM_PARSE_THINKING` | `adaptive` (default, more accurate) or `disabled` (about twice as fast) |
| `STORE_BACKEND` | `local` (the mirror) or `remote` (with `SPARQL_ENDPOINT`) |
| `COVKG_MIRROR_DIR`, `STORE_CACHE`, `QUERY_TIMEOUT` | mirror location, result cache file (or `off`), seconds per query |

## Project layout

| Path | What it does |
|---|---|
| `frontend/app.py` | Streamlit chat page: chart, table, SPARQL, PDF export |
| `backend/main.py` | FastAPI service |
| `backend/answer.py` | runs every step, from understanding to the finished answer |
| `backend/parser.py` | AI parser: plan schema, prompt, resolver, refusal checks |
| `backend/nlu.py`, `entities.py`, `followup.py`, `memory.py` | keyword rules, place and date matching, follow-up questions |
| `backend/query_builder.py` | plan → SPARQL templates → table |
| `backend/catalog.py`, `schema_sync.py` | what data exists, generated from the graph itself |
| `backend/overlap.py` | guards against adding up overlapping counts |
| `backend/provenance.py`, `grounding.py`, `verify.py` | sources of every number, the checks on the text, the on-demand recompute |
| `backend/charts.py`, `narrator.py`, `report.py` | charts, checked explanations, PDF report |
| `backend/llm.py`, `config.py` | AI provider chain, answer cache, settings |
| `mirror/` | download, load, check and audit the data |
| `store/` | SPARQL on the local copy or a remote endpoint, with a result cache |
| `benchmarks/` | gold question set, scorer, backend benchmark |
| `tests/` | offline tests and real-data checks |
| `docs/` | design and results (see below) |

## Status

| Phase | Work | State |
|---|---|---|
| 0 | Data integrity: quality audit, corrected comorbidity answers | done |
| A | 105-question gold set, scorer, baseline | done |
| D | AI parser with structured outputs; refusals instead of silent drops | done; blind hold-out run pending |
| D.5 | Provenance: sources, formulas, links, recompute on demand | done |
| B | Self-hosted SPARQL server with fallback to the local copy | planned |
| C | Pre-computed tables for sub-second whole-country questions | planned |
| E | Combining data sets: side by side, correlation | planned |
| E.5 | Chart choice and the final number check | planned |
| F | Interface: progress, "understood as" chips, data drawer | planned |

Current results:
- All 13 competency questions are answered correctly, end to end.
- All 34 real-data checks pass: every number in those answers traces to a source and recomputes exactly.
- 95 of 105 gold questions are understood correctly, up from 49 at the start.
- Every number in the explanations is grounded in the computed facts.

## Documents

- [docs/how_it_works.html](docs/how_it_works.html): the whole project in plain English, with a workflow diagram
- [docs/DESIGN_V2.md](docs/DESIGN_V2.md): the design, the phases and the owner's decisions
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): how the first version was built
- [docs/data_findings.md](docs/data_findings.md): problems found in the data and how they are handled
- [docs/BASELINE_PHASE_A.md](docs/BASELINE_PHASE_A.md), [docs/PHASE_D.md](docs/PHASE_D.md), [docs/PHASE_D5.md](docs/PHASE_D5.md): measured results per phase
- [docs/sample_report.pdf](docs/sample_report.pdf): an example PDF report
