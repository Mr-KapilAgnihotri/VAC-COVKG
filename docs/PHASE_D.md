# Phase D: the LLM parser (first pass, 20 Dec 2026)

## What changed
- **`backend/parser.py`, new.** Claude Haiku 5.5 fills in a plan form, and Groq takes over if Haiku fails. Code then resolves and validates the plan.
  - **Native structured outputs.** The schema is sent in `output_config.format` with `type: "json_schema"`, so every reply parses.
  - **The schema is generated from the catalog.** Data sets, levels, measures and intents are enums.
  - **Every field is required, and none is nullable.** Empty strings, 0, `"none"` and `"auto"` mean "not asked". That makes 0 optional and 0 union-typed parameters, against limits of 24 and 16.
  - **The grammar and prompt caches stay warm.** The schema changes only when the catalog's levels change. The system prompt, about 15.8k tokens, is read from the prompt cache.
  - **Retrieve-then-choose.** Every non-geographic member (up to 436 per level) is listed in the cached prompt, and the model chooses from those names. A near-name such as "Engineers" is looked up word by word in the catalog, and the answer notes how it was read.
  - **Places.** Places go through the EntityLinker. Codes such as "TX" and "NL" are accepted when a place is given on its own. Loose fuzzy guesses are refused ("Atlantis" is not read as Atlantic County).
  - **New intents and fields:** `align`, `correlate` and `catalog`, plus `per_100k`, `output_hint`, `why`, `followup_mode` and `sum_overlapping`.
  - **Follow-ups.** The model receives the previous plan and returns the complete new plan.
- **No silent filter drops.** Each case below now ends in a refusal that says why. Most also say what could be asked instead. None falls through to an unfiltered query.
  - A restriction that matches no member: the model must list it in `unmatched_terms`.
  - A member or place that cannot be resolved.
  - A measure the country does not hold. This was the "registered nurses → 19 million US cases" failure: US occupation data holds deaths only.
  - A level the country does not record (Turkey names major groups only).
  - A condition from another data set that cannot be matched day by day: US yearly deaths, or US hot days, since US weather records precipitation only.
  - A time window outside the data.
  - A grain finer than the data.
  - A window wholly before the data-quality cutoff. This returns `status: data_quarantined`.
  - Adding up overlapping comorbidity counts.

  The rules parser follows the same rule: its "**Not applied:**" partial answers are now refusals, and a subject word that only matches another data set ("nurses" in a question about cases) stops the question.
- **Catalog route.** Coverage questions are answered from `catalog.json`, with no query.
- **Align and correlate are parsed, but not executed yet.** They are understood, given one plan per data set, and then refused honestly: combining data sets is phase E.

## Avoiding overfitting
- **A 30% hold-out split** (`benchmarks/gold_eval.py: split_of`) keeps whole conversations and whole competency families (all five wordings of a question) on the same side.
- **Tuning saw only the tuning split.** The hold-out was scored once, at the end.
- **Few-shot examples are synthetic.** They use Poland, Croatia, Greece and Sweden, teachers and windy days; none is copied from the gold set.
- **Caveat:** the owner's brief named the nurses failure (O38), and the Phase A report listed O38 and O39. Both are in the hold-out, so those two items are not blind.

## Results (plan mode, Claude Haiku 5.5, `data/gold_plan_d.json`)
| | Phase A baseline | Phase D |
|---|---|---|
| All 105 | 49 (47%) | **95 (90%)** |
| Tuning split (74) | — | 71 (96%) |
| Held-out split (31) | — | **24 (77%)** |
| Paraphrase + multi-turn (exit test, bar 95%) | — | 23 / 25 (92%) |
| Rules only, no LLM | 45 | 47 |

- **Speed:** median parse 2.9 s, 90th percentile 4.3 s.
- **Cost:** all of Phase D tuning and measurement, four runs plus one test call, cost about $0.14 in Haiku credits. One parse costs about $0.0004.
- **Offline replay:** `python -m benchmarks.gold_eval plan --llm replay` reproduces 95/105 at no cost.

**The exit bar is not met yet.** The gap between tuning and held-out accuracy (96% against 77%) is the honest figure.

## Remaining failures (diagnosed after the final run; not tuned on)
1. **"…and give its population" is refused** (CQ1.2, CQ1.3, CQ1.5, all held out). Population is an extra output, but the schema has no field for it, so the model lists it as an unmatched filter. This is a schema gap: it needs a `with_population` field.
2. **The model picks a coarser level than the gold expects.** It chose the temperature *type* where the gold wants the temperature *subtype* (CQ7.2, CQ7.3), and the disease *type* where the gold wants the disease *subtype* (O20). It needs a rule to use the finest level the country records unless a coarser one is named.
3. **"Healthcare workers" is read as ten individual occupations** instead of the parent groups (O04, O32, CQ13.3). The gold accepts only the group names. These plans are arguably correct but incomplete. Either the scorer should accept any health occupation, or the prompt should insist on parent members. That is the owner's call.
4. **"Urban vs rural: which had more"** was read as a ranking, not a comparison (CQ4.2).

Fixing 1 and 2 is general work. After that, the hold-out needs fresh questions, because the current hold-out failures have now been seen.

## Second pass (20 Dec 2026): the gaps fixed before a fresh blind hold-out
The fixes were tuned on the tuning split only. The old hold-out was not re-run: its failures have been seen, so it no longer counts as blind. The owner is writing a fresh hold-out set for the exit-bar run.

1. **Population.**
   - New schema field: `include_population: boolean`. Population is an extra output, never a filter, so it no longer shows up as an unmatched term.
   - New schema field: `level_choice: "default" | "as_named"`.
   - The schema still has 0 optional and 0 union fields.
2. **Category level.**
   - When the user names no level, a split uses the catalog's default level, `Catalog.default_level`. That is the finest level in the dimension's hierarchy that every country asked about records, and that has at most 40 members. Examples: comorbidity uses the 21 disease subtypes; temperature uses the thermal subtype; US occupations use the 11 ISCO major groups, not 436 job titles.
   - A level the user names ("by disease type") is kept.
   - For members, the prompt asks for the most specific match in meaning ("scorching" means the hottest thermal subtype).
3. **"Healthcare workers": the gold set stays strict.**
   - US occupations do roll up to ISCO groups in CovKG (individual → minor → sub-major → major group), so selecting the ISCO group is required.
   - The prompt asks for ISCO group members whenever a group of people is described.
   - The resolver enforces it: more than three individual job titles are replaced by the ISCO groups that contain them. These are the sub-major groups when the titles span at most three of them, otherwise the minor groups. The answer says so in a note.
   - Up to three named jobs stay exactly as asked.
4. **Latency (per-call log in `LLM.call_log`, summarised in `_meta.llm_usage.parse_latency`).**
   - There is exactly one LLM call per question.
   - The prompt cache hits on 75 of 76 calls, with about 16.5k tokens read from cache per call. Uncached input is only about 35 tokens.
   - Time tracks output tokens: about 500 per question at the median, of which the JSON plan is about 170 and the rest is thinking. Each output token takes about 5.5 ms.
   - The easy speedup is to turn thinking off (`LLM_PARSE_THINKING=disabled`). It was measured on the tuning split:

| Parse thinking | Median parse | Median output tokens | Tuning split |
|---|---|---|---|
| adaptive (kept) | 2.67 s | 500 | **74 / 74** |
| disabled | 1.27 s | 172 | 64 / 74 |

Turning thinking off halves the latency but costs ten plans, so thinking stays on. For speed, the user interface can instead show progress while the parser works (phase F).

Tuning split after these fixes: **74/74** (`data/gold_plan_d2_tune.json`). Cost of this pass: about $0.05.


## Third pass (21 Dec 2026): the 13 competency questions end to end
An end-to-end run with the real data found three wrong answers that plan mode had scored as right. The gold set had not checked the fields that were wrong. The fixes are deterministic resolver rules:

- **Q4, urban vs rural:**
  - Two or more categories of one kind, compared, are split by their level, not summed. The rule applies only to compare, breakdown, share and rank intents, or to "vs"; "total cases on hot and very hot days" still sums.
  - `finalize` no longer replaces a category split with a split by place when a place is named.
- **Q5, vaccine hesitancy:**
  - The answer is a share of survey respondents for every intent: rank, compare, total, profile and trend. A trend gives a share per time step, and correlate keeps the ratio in the plan for phase E.
  - A split by the answers themselves is shown as percentages.
  - Raw counts appear only when the question asks for respondent counts.
  - Answers the model picks become the numerator only if they are some, but not all, of the real answers.
- **Q13, medical professions:**
  - Places must be traceable to the user's words: the linker's aliases and controlled fuzzy match, codes written as codes ("TX"), country adjectives ("Polish"), or the previous plan on a refine. An invented place is dropped, with a note.
  - With no country named, the answer covers the countries that can answer. A scope note names each country left out and why (Turkey: major groups only; US: deaths only).
  - A member name that exists at two levels follows the level of the other members picked with it ("Paramedical Practitioners" is both an ISCO minor group and a job title).
- **Scorer, suite-wide:**
  - An item with no places listed allows none.
  - Vaccine-hesitancy items require a share of respondents.
  - Every item whose answer is a split must state its `group_by`; a test enforces this.
  - Wordings that say "US" may name it; per-wording overrides are made with `_p(..., per=...)`.

**Results:**
- 13 of 13 competency questions are right end to end with the AI parser. Q4: 9,723,606 metropolitan and 4,666,599 non-metropolitan.
- All 21 real-data oracles pass.
- The tuning split scores 74/74 under the stricter scorer (replayed, no API cost).
- 295 offline tests pass.
- The blind hold-out has not been seen.
