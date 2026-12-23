# Phase D.5: provenance of every number (24 Dec 2026)

**Goal:** a researcher can see where each number comes from, and check it, without trusting the chatbot or the AI.

## What a user sees
**Sources block, always visible, plain English:** how the question was understood, each data set with its publication date and the period used, the formula with its numbers, and a CSV button.

**"Verify this answer", expandable (an appendix in the PDF):**
- a *Recompute from the raw records* button;
- the calculations, data-quality rules and countries left out;
- the matched CovKG IRIs, with CovKG's own links;
- dump files with SHA-256, every SPARQL query, and the provenance as JSON.

`[1]` `[2]` markers appear in the text when an answer uses more than one source.

## How it works
| Part | What it does |
|---|---|
| `backend/provenance.py` | builds `provenance` in the `/ask` response from what actually ran; the AI writes none of it |
| `backend/grounding.py` | decides what counts as a data value, traces it to a fact, catches values on the wrong name, places the markers |
| `backend/verify.py`, `POST /verify` | recomputes an answer from the raw records; on demand and in tests only |
| `mirror/fingerprint.py` | writes `data/dump_fingerprints.json` (SHA-256 per dump) and `data/member_links.json` |

**Fail closed, on data values only.** A sentence with a data value that matches no computed fact is withheld, and the answer says so. Years, dates, "top 10", "3 states", "per 100,000" and COVID-19 are not data values. A small number is one when it counts something ("7 deaths"). Tolerance is half of the last digit written.

**The right number on the right name.** "Texas 30k, California 45k" is rejected if it is the other way round. AI text that fails either check is replaced by the template.

**Why the largest value is right for comorbidity.** Each record lists the CDC's age-group counts together with their all-ages total, without labels. In all 17,868 records with several values, the largest is at least the sum of the others, as a total must be. For the record with 0, 13, 18, 30, 44 and 122, the parts add up to 105; CDC suppresses counts of 1 to 9 and equal values were merged, so parts can fall short.

**What the recompute proves.** It lists raw records with a plain SELECT and does the hierarchy, dates and arithmetic in Python, so it shares no query template with the answer. It does share the catalog's description of each data set (daily count or running total) and the audit's list of bad values. It cannot show that the question was understood as meant; "Understood as" is for that.

## Results
- **Exit test: 13 of 13.** Every number traces to a source. The 12 answered questions recompute exactly. Q2 is refused and cites the coverage catalog.
- Recompute time: under 15 s for 11 of the 12 answered questions; 155 s for Q4 (1.5 million US county records).
- 21 of 21 real-data oracles; tuning split 74/74 (replayed); 345 offline tests.

## Found on the way
- **Hesitancy shares rest on very few people:** Germany's 13.0% is 3 of 23 respondents. Answers now warn below 100 respondents.
- **The denominator query of comorbidity percentages was never shown.** It is now.
- **Rates per 100,000 are understood but not calculated yet.** The note now says the numbers are counts.
- **CovKG has no outside links** for diseases, race, weather, place of death, urbanicity or survey answers. The table says so; none are guessed.
- Many CovKG IRIs hold two `#` signs, which SPARQL rejects, and the site is not always up. IRIs are shown as text, not links.

## What later phases add to the same object
- **B:** endpoint identity and a "run this query" link.
- **C:** for each pre-computed table, its named graph, building query, template version, source fingerprint and check result.
- **E:** further numbered sources for combined data sets, and rates.
- **F:** the drawer design and a record viewer.
