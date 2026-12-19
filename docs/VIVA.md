# Viva notes: likely questions, short answers, and the evidence

Each answer says **what** and **why**, and points to the evidence in the repository.

## The data

**What is CovKG?**
A knowledge graph of COVID-19 data built as a statistical data cube with the W3C Data Cube vocabulary (QB) and its
OLAP extension (QB4OLAP): 9 cuboids (spatiotemporal cases and deaths, weather, air pollution, urbanicity,
vaccine hesitancy, comorbidity, ethnicity, place of death, occupation), 13 dimensions with hierarchies
(Admin2 -> Admin1 -> country -> continent; day -> month -> year), 43.75 million triples (paper, Table 5).

**Why a local mirror instead of the SPARQL endpoint?**
The public endpoint answers 404 (checked 27 Nov 2026). The authors publish Turtle dumps; we load them into
pyoxigraph, an embedded RDF store with a full SPARQL 1.1 engine. The same code can use a remote endpoint with one
setting (`STORE_BACKEND=remote`); this is tested over real HTTP against our own endpoint (`tools/sparql_server.py`).

**How do you know the mirror is complete and correct?**
`python -m mirror.build` compares the counts with the paper: spatiotemporal 2,316,587 observations (paper
2.32 M), weather 1,336,647 (1.34 M), urbanicity 1,572,241 (1.57 M); 43,780,769 triples (43.75 M, 0.07 % off,
reported as "close", not hidden). Every file is checked byte for byte against the server's size before loading.

**What was hard about the data?** (`docs/data_findings.md`: this is the strongest part of the viva)
1. Every dump repeats the shared members, so joining across graphs multiplies results (x5): each cuboid gets its
   own named graph and every query stays inside one.
2. Member IRIs contain two `#` (`ontology#Day#488`): invalid IRIs, loaded leniently, matched by names in queries.
3. Measures are strings, sometimes empty: guarded before conversion, or one empty value voids a whole SUM.
4. Mixed grain: an observation sits at county OR state level (and place of death at subtype OR type): UNION of
   branches.
5. **`Confirmed` means different things**: a running total for some countries and cuboids, daily counts for
   others. A naive SUM gave the United States 8.1 billion cases. The catalog measures the meaning per (cuboid,
   measure, country) from the data; even the US differs between cuboids.
6. Three value layouts; air pollution copies each day's count once per pollutant (summing gave six times the
   cases; counted once, it equals the spatiotemporal total exactly: 4,014,411 for South Africa).
7. US county data is garbled at the start and ends on 10 June 2021: a running total is read at its last day.
8. A typo in the published schema (`pollutants`), repaired by rule and recorded.

## The design

**Why does the LLM not write SPARQL?**
Correctness and safety. The query is the part that must be right; templates are tested and deterministic. The LLM
fills a JSON form whose every value is validated against the generated catalog. An LLM mistake can at worst be a
rejected slot, never a wrong or harmful query.

**Then what is the LLM for?**
Two things rules do badly: paraphrases ("worst-hit", "how did Italy fare") and fluent prose. It is optional:
`USE_LLM=false` answers everything with rules and templates, and all tests run that way.

**How do you stop the LLM from inventing numbers?**
Python computes every number into a facts dictionary. The LLM's prose is checked: any number that is not in the
facts (allowing rounding such as "5.2 million") rejects the prose and a template answer is shown. Limit, and the
honest answer: this catches invented numbers, not a true number in a false sentence. That is why the facts sent
are minimal, and why the prompt forbids claims of totals or shares not in the facts.

**What did testing the real LLM teach you?**
It was confidently wrong in plausible ways: it moved a question to the wrong cuboid, read the year 2021 as
"top 1", read "last year" as 2025, turned "worst-hit" into deaths, called the sum of five bars "the country's
total", re-sent a window during a follow-up, and grouped "Europe" by state. Each became a guard rail with a
test (`tests/test_llm_guards.py`). Lesson: an LLM in a data system needs validation of everything it fills.

**Why generate the catalog instead of writing it?**
It is the contract between language and queries. Generated from the TBox and the data, it cannot drift, and it
found things a hand-written table would have got wrong (the US running total in one cuboid but daily in another).

**How do follow-up questions work?**
Dialogue-state tracking with slot carry-over: the state is the previous turn's slots; a follow-up states what
changes and inherits the rest. "Their" refers to the members shown in the last answer. Memory is bounded (10 turns,
60-minute idle limit), structured (no chat text), and in-process.

**Why one query per "semantics group"?**
Because the same SPARQL aggregate cannot mean "new cases" for both kinds of country: SUM for daily counts, last
value minus value before the window for running totals. Countries are partitioned, each group gets its own query,
and pandas combines them. Every number the chatbot shows means "new in the window".

**How did you make it fast?**
Three measured steps: join top-down from the named country (64.7 s -> 4.3 s); read a running total's latest
value in one pass with a sortable "date|value" stamp (a two-pass version took 14 hours on the US); and a SQLite
result cache (repeats in milliseconds). Whole-country scans are still about a minute cold: precomputed
aggregates would be the next step. Figures: `benchmarks/results.md`.

## Evaluation

**How is it tested?**
About 195 offline tests. The fixtures are small Turtle files that copy CovKG's quirks (double-# IRIs, repeated
members, mixed grain, a running total with a garbled spike, replicated copies), plus the real CovKG schema. Each
data trap and each LLM failure has a test named after it. The LLM is tested with a fake client (request shape,
caching, refusals), so tests never spend credits.

**How do you know the numbers are right?**
Synthetic cubes where the right answer is known by construction (Italy's running total grows at exactly twice
Germany's daily rate), cross-checks between cuboids (air pollution vs spatiotemporal, identical), and plausibility
against the real pandemic (India's delta wave peaking in May 2021; Italy's omicron jump on 31 Dec 2021).

**What are the limitations?**
- Whole-country questions are slow the first time (about a minute); cached after.
- Semantics are inferred from three sample regions per country; a country reporting inconsistently could be
  misjudged (it is reported as "mixed" or "unknown" and said so in the answer).
- Coverage is uneven: several cuboids have only US data; Germany has no death counts; the US stops in June 2021.
- The LLM can still phrase a true number misleadingly; the grounding check cannot catch that.
- Air-quality bands look evenly spread (about 17 % each in South Africa), which may reflect how CovKG built the
  data; it is flagged as a question, not used as a finding.

**What would you do next?**
Pre-aggregate country x day tables at build time (whole-country questions in milliseconds); link members to
Wikidata (`owl:sameAs`) for population, to show rates per 100,000 instead of raw counts; an evaluation set of
paraphrased questions with expected plans, to measure the LLM's added value quantitatively.
