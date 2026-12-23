# CovKG visual analytics chatbot v2: engineering design

**Revision 3, 19 Dec 2026.** This revision merges the owner's review with the first draft. Every claim of fact was checked against the data or the network the same day (§0). Nothing is implemented yet. The owner's decisions are recorded in §9.

Goal: a plain-English question about any combination of the nine CovKG data sets gets:
- **correct numbers first**;
- an **interactive chart** only where a chart adds something;
- a **text** that answers, explains what the chart shows, and states its scope.

The LLM reads language and nothing else. Every number comes from SPARQL over the knowledge graph, through tested templates.

---

## 0. Verified facts the design rests on

| # | Fact (checked 19 Dec 2026) | Consequence |
|---|---|---|
| F1 | All nine dumps use the **same IRIs** for countries, regions, days, months and years. | They already form one graph. Data sets connect through shared members; no links need inventing. |
| F2 | Each dump **repeats** those shared members. | Merging dumps naively multiplies joins (×5). Shared members must be deduplicated once (§2.1). |
| F3 | Grains differ (table below). **US state × month** is where six data sets meet. | Joins happen at the finest **common** grain (§2.2). |
| F4 | **Comorbidity categories overlap.** In Jan 2021 the deaths summed over the 21 conditions are **493,191**, against about 95,000 US COVID deaths that month. Each death lists several conditions. | Never sum or share across conditions. A share means "share of COVID deaths **mentioning** X", with the core death count as denominator (§2.4). **Today's comorbidity shares and totals are wrong and must be fixed first (§8, phase 0).** |
| F5 | Countries record different levels of one dimension (occupation: US individual, Slovakia minor, Turkey major ISCO-08 groups). | A **dimension-level lattice** sits beside geography and time (§2.2). |
| F6 | Running totals are garbled at the start of the US county series (Los Angeles shows 193,576 cases on 22 Jan 2020). | Semi-additive totals use the **latest value**, never `MAX` (§2.4). |
| F7 | The local engine is **Oxigraph** (pyoxigraph), not rdflib. Whole-US queries take 60–90 s because of **data volume and query shape** (a running total per county over 1.5 M rows), not a slow engine. | The fix is **pre-aggregation** (§4.2). A different engine may help, but must be measured, not assumed (§4.3). |
| F8 | `bike-csecu.com/sparql` gives 404; `covkg.bike-csecu.com/sparql` redirects to that 404. **`bike-csecu.com:8890/sparql` is a live Virtuoso but holds other lab data sets, with 0 CovKG observations.** The dump site works. | No public endpoint serves CovKG today. The primary must be self-hosted (§4.1). |
| F9 | The dumps contain IRIs with **two `#`** (invalid IRIs). | Strict loaders may reject or rewrite them. Each engine must pass a load-and-count test before it is chosen (§4.3). |
| F11 | **One comorbidity record holds several death values.** 85,070 values sit on 27,846 records; 17,868 records have 2–10. They are age groups plus the all-ages total, written as an unordered list: Texas, influenza and pneumonia, Jan 2021: 11, 882, 0, 1254, 127, 1626, 1652, 356, 54, **5962** (the first nine sum to 5962). Equal values were merged and small cells (1–9) suppressed, so the parts are incomplete. In **all 17,868** records the largest value ≥ the sum of the others. | Per record, take the **largest value** (the all-ages total). Never sum a record's values. Today's code sums them and roughly **doubles every comorbidity figure**. |
| F12 | **134 core case records for Košice (Slovakia), 13 Apr – 19 Nov 2020, hold 2–3 values.** One value matches the occupation data for the same region and day (25 Aug: core values 3 and 57, occupation 57; 27 Aug: 19 and 3, occupation 19). The weather copy has the same 134 records. | Contamination from the occupation data. The real value is the one left after removing values that equal an occupation value for the same region-day (**to be verified for all 134** in phase 0). Today's code adds both, inflating Košice. |
| F13 | Running totals: today's code reads the latest value **per county first, then sums** (correct order). But a window total for one county is not protected when its "before" value is corrupted. Example: Los Angeles shows 193,576 on 22 Jan 2020, so a window starting just after gives a large negative number. Trends clamp negative steps to 0 with a caveat; window totals do not. | A data-quality audit (§2.6) finds and quarantines such values; window totals get the same explicit handling as trends. |
| F10 | Wikidata populations are **already pre-cached** (`data/population.json`, 4,209 places, fetched once). Each is a single recent figure, not a per-year series. | Rates are labelled "per 100,000 (population: Wikidata, year Y)". Places without a population get no rate, and the answer says so. |

| Data set | Geography | Time | Countries | Measure kind |
|---|---|---|---|---|
| spatiotemporal (core) | adm2 / adm1 | day | 20 | cases, deaths: running total or daily, per country |
| weather | adm2 / adm1 | day | 19 | class of a region-day, plus counts |
| urbanicity | adm2 | day | US | fixed class of a county, plus counts |
| air pollution | adm1 | day | IN, ZA | class per pollutant (rows copied per pollutant) |
| vaccine hesitancy | adm1 | day | 9 | survey responses (counts of answers) |
| occupation | adm1 | day (SK, TR) / **year** (US) | 3 | counts per ISCO level |
| comorbidity | adm1 | month | US | **overlapping** mentions |
| ethnicity | adm1 | month | US | deaths per race (overlap to be tested, §2.4) |
| place of death | adm1 | month | US | deaths per place type / subtype |

---

## 1. Pipeline

```
question ──► [1] Parser: LLM → JSON plan (Haiku → Groq → rules)
               │    retrieve-then-choose: candidate members are given to the LLM
               ▼
            [2] Resolver: names → IRIs (aliases, controlled fuzzy, coverage-scoped homonyms)
               │    catalog questions ("what data for India?") → [7] directly, no SPARQL
               ▼
            [3] Join planner: data sets, common grain (geo × time × dimension level),
               │    mode filter / align / correlate / refuse (+ nearest answerable questions)
               ▼
            [4] Query builder: one SPARQL per data set (templates; never from the LLM)
               ▼
            [5] Source router: pre-aggregates → self-hosted endpoint → official → local copy
               ▼
            [6] Python: joins, derived measures, statistics, result checks, takeaways
               ▼
            [6.5] Visualization planner: text-only or chart; which chart
               ▼
            [7] Narrative: answer → what the chart shows → scope & caveats; number check
               ▼
            UI: streamed progress, "Understood as" chips, chart, drawer (table, CSV, SPARQL)
```

---

## 2. Connecting the data sets

### 2.1 One graph, no duplicates
- A named graph `…/graph/dimensions` holds every country, region, day, month, year and dimension member **once**, with its roll-ups and Wikidata `owl:sameAs` links.
- Fact graphs hold only observations.
- Built by `mirror/build.py` and loaded into every engine.

### 2.2 The grain lattice
A plan touching several data sets is executed at the **finest grain all of them reach**, on three axes:
- **geography:** adm2 → adm1 → country;
- **time:** day → month → year;
- **dimension level:** for example ISCO individual → minor → sub-major → major.

The axes are computed from the catalog, never written per pair. Examples:
- weather × comorbidity → US adm1 × month;
- occupation US × weather → adm1 × year;
- occupation Slovakia vs Turkey → major ISCO group. A comparison at a finer level is refused with the reason.

### 2.3 Modes
| Mode | When | Where it is computed |
|---|---|---|
| **Filter** | The condition is a class of a region-day (weather, air quality, urbanicity) and the subject is daily at the same region level | **Small subject** (occupation, hesitancy, under ~50k rows): SPARQL sub-select, as built today (1–2 s, verified). **Large subject** (US county cases): join with the pre-aggregated region-day class table in Python (§4.2). |
| **Align** | Data sets meet at a coarser grain | **One SPARQL per data set**, each aggregated to the join grain (at most a few thousand rows), run in parallel and joined in Python (DuckDB). No two fact graphs are ever joined inside SPARQL, and each single-data-set result is cached and reused across questions. |
| **Correlate** | The question asks for a relation | Align, then statistics (§2.5). |
| **Apportion: never** | A coarse total would be split by a finer condition (yearly deaths by hot days) | Refused, with the reason and nearest answerable alternatives (§3.4). |

**The period used is always the intersection of the data sets' coverage.** For example, US county cases end 2021-06-10 while comorbidity runs to 2022-02. The answer states the period actually used.

### 2.4 Measure semantics (stored in `catalog.json`, computed where possible)
| Kind | Over time | Over geography | Over categories | Data sets |
|---|---|---|---|---|
| additive (per period) | SUM | SUM | SUM | daily counts (many countries), place of death, occupation |
| semi-additive (running total) | **latest value** in the window minus latest before it | SUM | SUM | US, India, NL … in the core and weather data |
| overlapping mentions | SUM | SUM | **never** | comorbidity (F4). Share = mentions ÷ core deaths at the same state-month. |
| survey responses | SUM | SUM | ratio of sums only | vaccine hesitancy (already ratio of sums) |
| class of a region-day | count of days / share of days | defined roll-up (below) | n/a | weather, air pollution |

- **Values per record** (F11, F12): the catalog records each measure's multiplicity, computed, not typed:
  - `single`;
  - `max_is_total`: take the largest value, verified when every multi-value record has max ≥ sum of the others;
  - `contaminated`: drop values equal to another cuboid's value for the same region-day; if more than one value remains, the record is quarantined.

  Anything else stops the catalog build with an error. A new pattern is never guessed.
- **Overlap detection, per hierarchy level.** Each level (type, subtype; ISCO major … individual) is tested **on its own**, never by summing a parent and its children.
- **Denominators come from the same source family.** CovKG's US comorbidity, ethnicity and place-of-death data come from CDC death certificates; the core counts come from a different tracker, and the two differ by state-month (plus CDC suppresses cells of 1–9). So:
  1. **Overlap test:** a level is `overlapping` if its sum exceeds the **place-of-death total** for the same state-month (place of death is mutually exclusive and from the same CDC family) by more than 5% in most state-months. Months where any single condition exceeds that total are listed as data conflicts, not hidden.
  2. **Shares:** "% of COVID deaths mentioning X" uses the place-of-death total as denominator, with the source named in the scope line. The core count is shown only as a cross-check.
  3. **Phase 0 verifies** that comorbidity carries no "all conditions" record of its own (checked: no unnamed condition records exist). If one is found, it is preferred.
- **Class roll-up definition.** "Hot days in Texas in July" = the share of **observed** county-days in Texas classified *Hot* (unweighted). Counties or days without a weather record are left out of the denominator, not counted as "not hot". The unit is "% of observed county-days", and the definition is printed in the chart subtitle. Population weighting is an explicit option, not the default.
- **Air pollution with no pollutant named** (rows are copied once per pollutant): a condition such as "on hazardous-air days" means **any pollutant hazardous** for that region-day, counted once per region-day (built today and verified on Q11). A split by band defaults to PM2.5. In both cases the rule is shown as an "Understood as" chip the user can change.

### 2.6 Data-quality audit (runs at build time; its output is part of the catalog)
| Rule | Detects | Treatment |
|---|---|---|
| multi-value records | F11, F12 | per multiplicity rule above |
| start-up corruption | a running total whose early values exceed its later values for more than N days (Los Angeles, Jan–Apr 2020) | those values are **quarantined**: never used as "before" or "latest" values |
| downward revision | a running total that falls for a few days, then resumes | window totals: latest minus before as usual (a revision is part of the net change); trend steps below 0 are shown as 0, with the count of such corrections in the caveat. A window total below 0 is never shown; the region is listed as "inconsistent data" instead |
| suppressed cells | CDC cells of 1–9 recorded as missing | counted as unknown, not 0; mentioned when they touch the answer |

Every rule has a fixture test and a count in `catalog.json`. An answer that touches a quarantined value says so. The rules only quarantine and flag; they never invent replacement values.

### 2.5 Correlation rules
- **Cross-sectional** (across regions): Spearman r_s, n, and a bootstrap 95% CI. Counts are converted to **per 100,000** by default (raw counts mostly rediscover population). Raw counts only when asked.
- **Temporal** (across periods in one place): consecutive periods are not independent, so **no p-value or CI** is shown. The result is labelled "co-movement over time, not evidence of a relation". It is also offered on month-to-month changes, which removes the shared trend.
- **n < 10:** refused, with nearest alternatives. **n 10–19:** shown and flagged "low n".
- **Always:** a scatter plot with region labels, n and r_s on the chart. "Correlation is not causation"; "regional figures say nothing about individuals" (ecological fallacy).

---

## 3. Understanding the question

### 3.1 LLM parser contract
- **Providers:** Anthropic Haiku primary (tool use with a JSON Schema, prompt caching), Groq second, the rule parser last.
- **Schema:** enums generated from the catalog: data sets, measures, levels, intents.
- **New fields:**
  - `followup_mode: new | refine`, which says whether the previous plan's filters carry over;
  - `normalize: raw | per_100k`;
  - `output_hint: auto | text | chart` (honoured only if the result allows it).
- **Intents:** `total, rank, trend, compare, share, breakdown, profile, filter, align, correlate, catalog, explain`.
- **The LLM never outputs** numbers, SPARQL or IRIs.

### 3.2 Retrieve-then-choose (instead of embeddings)
Free-text names go through two passes:
1. **Retrieve.** A lexical search of the real members (aliases, token similarity) returns the top candidates for each name. Small dimensions (21 diseases, 12 temperature classes, ISCO groups) are listed in the cached prompt anyway.
2. **Choose.** The LLM picks from **real candidate names only**. Semantic synonyms ("heart disease" → "Ischemic heart disease" / "Heart failure"; "healthcare workers" → the health ISCO groups) are handled by the LLM, which understands them, instead of by an embedding index that would need its own testing.

A name with no good candidate is never dropped. The answer says it was not found.

**Broad groups in large dimensions.** Lexical search cannot turn "healthcare workers" or "teachers" into titles such as "Registered Nurses" or "Phlebotomists". So:
1. The **ISCO-08 upper hierarchy** (major, sub-major and minor group labels, about 150 short labels) is in the cached prompt.
2. The LLM picks a **hierarchy node** (e.g. sub-major 22 Health professionals + 32 Health associate professionals).
3. The resolver expands the node through the dimension graph to the level **each country records** (US: individual occupations; Slovakia: minor groups; Turkey: the major group). Where a country only records a coarser level than the node, the answer says so.

The same applies to the disease hierarchy (disease type → subtype).

### 3.3 Resolver rules (places)
- **Alias map:** ISO codes, US state abbreviations, common English names ("US", "USA", "Czechia"). The LLM also normalizes ("Czech Republic" → as written in CovKG).
- **Controlled fuzzy for typos:** per-token edit distance ≤ 1 (≤ 2 for tokens of 7+ letters), the same number of words, and a length ratio ≥ 0.8.
  - This replaces the first-letter rule, which blocked typos in the first letter.
  - Plain token-set scoring is rejected: it is what read "as well" as Caswell County.
- **Homonyms** (Georgia the state or the country; New York state or county):
  1. first narrowed to members that **have data** in the data sets asked;
  2. then, if still ambiguous, one clarifying question with clickable choices.
- **Rule-vs-LLM disagreements** are logged for evaluation and **not shown to users**. The "Understood as" chips are the user's view and control.

### 3.5 Follow-ups and "why" questions
**Refining a previous question** (`followup_mode: refine`) is merged by fixed rules:
1. New slots replace old ones.
2. Old filters that still fit the (possibly new) data set carry over.
3. Filters that no longer fit are **dropped and named** in "Understood as" (e.g. "dropped: hot days, which the comorbidity data cannot be matched with").

**Causal "why" questions** ("why did January 2021 spike?") are answered only with what CovKG holds: the shape of the data (when it rose, where, which dimensions changed), with "CovKG does not record causes such as variants or lockdowns". External causes are never asserted. The narrator prompt forbids them, and a word-list check rejects texts that name them.

### 3.4 Catalog questions and refusals
- **Catalog route.** "What data is there for India?", "Which period does US comorbidity cover?" and "Why can't you show X?" are answered from `catalog.json` with **no SPARQL**: text, plus a small table if several data sets are compared.
- **Nearest answerable questions.** Every refusal gets 2–3 clickable alternatives, generated by the planner from the catalog:
  - the same measure in a covered country;
  - the same countries with a related data set;
  - a coarser grain that works.

  They are deterministic, never LLM-invented, and each must pass the planner before it is offered.

---

## 4. Data sources and speed

### 4.1 Router order
1. **Pre-aggregated tables (§4.2)** for plans that match a materialized grain.
2. **Self-hosted SPARQL endpoint** (primary for live queries).
3. **Official endpoint.** Monitored. It is skipped automatically while its fingerprint does not match (today: 8890 has no CovKG; `/sparql` is a 404).
4. **Local copy** (Oxigraph, in process). Labelled "local copy (remote unavailable)".

Per query: a timeout and a circuit breaker (retry after 5 min). Answers are labelled with their source; caches are keyed by query and source.

**Fingerprint:**
- triple count per named graph;
- a hash of 200 observations taken with a deterministic `ORDER BY` (never `RAND()`);
- numbers and dates canonicalized before hashing (`1.0` = `1.0e0` = `1`), so engines that print numbers differently do not trigger false lockouts.

### 4.2 Pre-aggregation (the latency fix)
CovKG is static, so the expensive work is done once.
- **What is built:** for each data set, measure and country, tables at **region × day** (where needed for filter), **adm1 × month** and **country × month**. They hold new values (running totals already differenced), class shares, response counts and overlap flags.
- **How:** with the **same SPARQL templates** against the primary endpoint, stored as Parquet and queried with DuckDB. Expected latency is under 0.5 s.
- **Provenance:** the SPARQL that built each table is kept and shown in the answer's drawer.
- **Freshness:** tables are fingerprinted with the source they came from.
- **Verification:** before a table is used, it is checked against live SPARQL on:
  - each country's total;
  - the row count;
  - 10 randomly chosen (fixed seed) region × month cells, which catches shifted months or regions that cancel out in a total.
- **Fallback:** plans outside the materialized grains (one county, one day, an unusual filter) go to live SPARQL.

This keeps the knowledge graph the source of truth. Pre-aggregation is a verified cache of graph queries, not a second data source.

### 4.3 Choosing the self-hosted engine (measured, not assumed)
Candidates:
- **Virtuoso**: the engine CovKG was published on, and lenient with odd IRIs;
- **Oxigraph server**: the same engine as today, so it is known to load these dumps;
- **Jena Fuseki TDB2**: may warn on or reject the double-`#` IRIs (F9).

Phase B loads the dumps into each candidate in Docker. Each must:
1. reproduce the Table 5 triple counts and the 21 real-data oracle values exactly, **over the full HTTP round trip** (results containing double-`#` IRIs must come back intact in JSON);
2. then win on timing for 6 benchmark queries (whole-US running totals, Italy by month, comorbidity by month, a filter, an align).

Virtuoso is the expected winner. The decision is the benchmark's.

---

## 5. Visualization planner (step 6.5)

### 5.1 Decision matrix
Inputs: intent, result shape (rows, series, periods), data types, and whether values are comparable on one scale.

| Result | Output | Chart | Never |
|---|---|---|---|
| one number, a refusal, a catalog answer, or ≤ 2 values | text (+ KPI card for a number) | none | a bar chart with 1–2 bars |
| trend, ≥ 3 periods | chart + text | line (≤ 6 series), small multiples (> 6) | bars for dense daily series |
| rank / compare, ≥ 3 items | chart + text | **horizontal** sorted bars | vertical bars with long labels |
| share / breakdown of **non-overlapping** parts | chart + text | donut (≤ 5 parts), 100% stacked bar or sorted bars (> 5) | a pie with > 5 slices |
| **overlapping** categories (comorbidity) | chart + text | sorted bars of "% of deaths mentioning X" | any part-of-whole chart |
| geography, ≥ 5 regions | chart + text | choropleth of **rates** (per 100k), sorted bars as fallback | a raw-count map (it is a population map) |
| align (different units) | chart + text | vertically stacked panels with a shared time / region axis | dual-axis charts |
| correlate | chart + text | scatter with region labels, trend line, r_s, n, CI | lines overlaying raw counts |

**Maps need geometry.** Plotly ships outlines only for world countries and US states. Other countries' regions (adm1 of India, Italy, Turkey …) and US counties need bundled boundary files.
- `geo_registry.json` maps CovKG place IRIs to ISO-3 codes, US state codes, and feature IDs in the bundled files.
- **A map is drawn only if ≥ 80% of the regions in the result have a mapped outline.** Otherwise a sorted bar chart is drawn and the fallback is noted.

**Readable charts.**
- Bar charts grow in height with the number of bars, or show the top 15 with a "show all" toggle.
- Aligning **across regions** uses side-by-side horizontal panels sharing the region axis. Stacked panels are for time.

**Charts are Plotly**, already in use. Plotly's JSON figure is a declarative spec; it is interactive (hover, zoom, series toggles) and already exported to the PDF. Changing to Vega-Lite would mean rework without gain.

### 5.2 Deterministic takeaways (step 6)
Computed in Python from the plotted data only:
- peak and trough with dates;
- % change over the window;
- top-3 concentration;
- outliers (IQR rule);
- gaps (missing periods or regions);
- r_s, n and CI.

These, plus the chart's encoding (title, axes, units, normalization), are the only inputs to the narrative.

### 5.3 The drawer under every visual
- the data table;
- a CSV download;
- the SPARQL and its source (endpoint / pre-aggregate / local);
- a raw ↔ per-100k switch where population exists.

---

## 6. Narrative contract (step 7)
With a chart:
1. **Answer** (1–2 sentences).
2. **What the chart shows:** the takeaways from §5.2.
3. **Scope and caveats:** grain, period actually used, normalization and population source, regions left out, overlap, n.

Without a chart: parts 1 and 3 only.

**Who writes what:**
- **Factual sentences** (peaks, rankings, totals, shares) come from **templates**, so a number can never be attached to the wrong place.
- **The LLM writes only the 1–2 sentence lead-in**, plus connective wording when it is on.

**Checks on any LLM text:**
- every number must match a fact from step 6 (within rounding);
- every (place or category, number) pair must match the facts, which catches "Texas 45k, California 30k" swapped;
- no external causes (§3.5).

On failure there is one repair pass, then the template text alone.

---

## 7. UI
- **Streamed progress:** "Understanding … → Querying 2 data sets … → Checking results … → Building the chart and explanation".
- **"Understood as" chips** (place, period, measure, data sets, normalization): click to change; this re-runs without the LLM.
- **Starter panel:** examples of a text answer, a trend, a filter, an align and a correlation. The coverage panel and the VAC / Chat switch are kept.

---

## 8. Build order (each phase ends with a measured exit test)
| Phase | Work | Exit test |
|---|---|---|
| **0** | **Data integrity, fixing today's wrong numbers:**<br>(1) values per record: largest value for comorbidity (F11), occupation contamination removed from Košice (F12, verified for all 134 records first);<br>(2) start-up corruption and revision rules for running totals (F13);<br>(3) overlap per level against the CDC place-of-death denominator; "% of COVID deaths mentioning X"; no sums or shares across overlapping conditions;<br>(4) re-check the 21 real-data oracles, rewritten to the corrected rules (the old Q3 oracle also summed record values). | Fixture test per rule; corrected oracles pass; a list of every answer that changed and by how much |
| A | Gold set and harness: the 13 competency questions × 5 paraphrases; the owner's 40 questions (15 paraphrases, 10 multi-turn, 10 cross-data-set, 5 traps); offline replay of recorded LLM replies | **Baseline report of today's system** on every metric |
| B | Self-hosted engine benchmark and choice; router; fingerprint; dimensions graph | Same 21 oracle values from every source; kill-test of the fallback |
| C | Pre-aggregated tables + DuckDB; verification against SPARQL | Whole-US questions < 1 s; table totals = live SPARQL |
| D | LLM parser (schema, retrieve-then-choose, resolver, `followup_mode`, catalog route) | Plan accuracy ≥ 95% on paraphrases and multi-turn |
| D.5 | Provenance: sources, formulas, links, fingerprints, on-demand recompute | Every number of the 13 answers traces to a source and recomputes exactly |
| E | Join planner: grain lattice (geo, time, ISCO), filter / align / correlate, nearest-answerable suggestions | Cross-data-set gold questions = oracles; traps refused |
| E.5 | Visualization planner, takeaways, narrative contract, number check | Chart choice ≥ 95% appropriate; 100% grounded numbers |
| F | UI: streaming, chips, drawer, rate switch, starter panel | Browser-verified, VAC and Chat modes |

**Phase 0 status (19 Dec 2026): done.** `mirror/audit.py` (rules R1 values per record, R2 copied series,
R3 running totals), the quality graph, `backend/overlap.py`, per-measure quality marks, answer caveats; 21 real-data
oracles and the offline suite pass; before/after answers in `data/answers_diff.txt`. Findings beyond F11–F13:
Turkey's core cases are its occupation records (left out of case questions); Denmark has a 42-day garbled start
like the US; the denominator for "% of deaths mentioning X" is the CDC place-of-death total.

**Phase A status (20 Dec 2026): baseline measured.**
- The gold set is in `benchmarks/gold_set.py`; the harness is `benchmarks/gold_eval.py` (plan mode in seconds with no data store; full mode against the store; LLM record and replay); the report is `docs/BASELINE_PHASE_A.md`.
- Owner's revision (20 Dec): Q5 asks about Italy's cases; Q29, Q30, Q32 and Q33 use US rainy days; Q28 stays the US hot-day refusal test.
- Empty answers now carry `facts.status`: `ok`, `no_records` or `data_quarantined`. Data the audit set aside is never reported as "no cases were recorded".
- LLM chain: Claude Haiku 5.5, then Groq, then rules.
- Baseline (parser and narration recorded with Claude Haiku 5.5; about $0.05 in API credits):
  - 58 of 105 fully correct;
  - plan accuracy 59% (bar 95%);
  - chart 77% (bar 95%);
  - numbers grounded 100%;
  - traps refused 75% (bar 100%);
  - median 1.6 s.

**Phase D status (20 Dec 2026): first pass, exit bar not met.** Details in `docs/PHASE_D.md`.
- `backend/parser.py`: native structured outputs (schema from the catalog, no optional or union fields), retrieve-then-choose, resolver, validator.
- No silent filter drops: a restriction that cannot be applied refuses the question; "Not applied" partial answers are gone.
- Plan accuracy 95/105 (baseline 49): tuning split 71/74, held-out split 24/31; paraphrase + multi-turn 23/25 (bar 95%).
- About $0.14 in Haiku credits.
- Second pass: `include_population`, catalog default levels, ISCO groups enforced for groups of workers, a latency log. Tuning split 74/74. A fresh blind hold-out from the owner comes next.

**Phase D.5 status (24 Dec 2026): done.** Provenance of every number; details in `docs/PHASE_D5.md`.
- Sources block, Verify section, PDF appendix; provenance object in `/ask`; `POST /verify` recomputes from raw records on demand.
- The name-and-number check of §6 is brought forward from E.5.
- Exit test 13/13: every number traces to a source and recomputes exactly.
- Phase C tables must carry their named graph, building query, template version, source fingerprint and check result.

Phase 0 comes first because it is a known wrong answer in today's system. Phase A comes next so every later phase is measured against a baseline.

---

## 9. Decisions (owner, 19 Dec 2026)
1. **Primary endpoint:** self-hosted in Docker, engine chosen by the phase B benchmark (Virtuoso expected); official endpoint second (monitored; no CovKG data today); local copy last.
2. **Parser:** Anthropic Haiku → Groq → rules.
3. **Correlation:** allowed. n ≥ 10 (10–19 flagged), per-100k by default across regions, temporal results without p-values, always a scatter plot.
4. **Gold set:** the owner writes 40 questions in four groups.
5. **Release bar:**
   - 100% numbers correct when the plan is right;
   - ≥ 95% plan accuracy;
   - ≥ 95% appropriate chart choice;
   - 100% grounded narrative numbers;
   - 100% refusal on hard traps (apportioning, no coverage);
   - ≥ 95% on ambiguous clarifications.
