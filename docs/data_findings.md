# CovKG: what the dumps really contain (verified 27 Nov 2026)

Source: the 10 Turtle dumps from https://bike-csecu.com/datasets/CovKG/ (5.8 GB), loaded into
`data/mirror` (pyoxigraph, 6.5 GB on disk, one named graph per file, about 2.5 min bulk load).

## Size check against the paper (Table 5)
| Cuboid | Observations (mirror) | Paper |
|---|---:|---:|
| Spatiotemporal | 2,316,587 | 2.32 M |
| Urbanicity | 1,572,241 | 1.57 M |
| Weather | 1,336,647 | 1.34 M |
| Air pollution | 157,662 | |
| Comorbidity | 27,846 | |
| Place of death | 8,394 | |
| Ethnicity | 7,311 | |
| Vaccine hesitancy | 2,425 | |
| Occupation | 1,918 | |
| **Triples** | **43,780,769** | 43.75 M |

## Corrections to the project brief
1. **Namespaces.** `cdw: <http://bike-csecu.com/datasets/covid/cdw#>`; measures and level properties are
   `covProperty: <http://bike-csecu.com/datasets/covid/cdw/covProperty#>` (`Confirmed`, `Deaths`, `day`,
   `adm1`, `adm2`, ...); attributes are `covAttribute: <.../cdw/covAttribute#>` (`dayName`, `countryName`,
   `inMonth`, `inAdm1`, `inCountry`, ...); data sets are `.../cdw/data#<name>Dataset`, except ethnicity and
   urbanicity, which are `cdw#<name>Dataset`.
2. **Germany has case data.** 14,785 spatiotemporal observations (16 states, at state level; `Deaths` empty).
   There are 20 countries with case data, not 21.
3. **Mixed geographic grain.** An observation is recorded EITHER at Admin2 (its `adm1` is the empty
   placeholder `ontology#ADM1#`) OR at Admin1 (its `adm2` is the placeholder `ontology#ADM2#`):
   - via Admin2 (2,160,680 obs): United States 1,572,241, Netherlands, Denmark, Italy, Greece, Bangladesh, Ireland
   - via Admin1 (155,907 obs): Indonesia, Sweden, India, Afghanistan, Germany, Croatia, Finland, Poland,
     Lithuania, South Africa, Austria, Slovakia, Turkey
   So the country of an observation is `COALESCE(adm2 → inAdm1, adm1) → inCountry`.
4. **Members are repeated in every file.** Querying with `use_default_graph_as_union=True` multiplies
   joins by the number of graphs that hold the member (×5 seen). Run analytical queries inside
   `GRAPH <https://bike-csecu.com/datasets/CovKG/graph/<folder>> { ... }`.
5. **Invalid IRIs.** Members are named like `ontology#Day#488` (two `#`). They load only in lenient mode
   and cannot be written in SPARQL text; match by name literals or `FILTER(STR(?x) = "...")`.
6. **Measures** are strings and may be `""` (for example `Deaths` for Germany and in vaccine hesitancy).
   Guard before `xsd:decimal()`. 268 spatiotemporal observations carry two `Confirmed` values.
7. **The meaning of `Confirmed` differs by country** (checked on one region per country, by the share of
   day-to-day falls in its series):
   - *running total* (falls < 5 %): India, Netherlands, Denmark, Afghanistan, Croatia, Ireland, Indonesia,
     and almost surely the United States (a plain SUM over days gives 8.1 billion US cases, which is impossible);
   - *daily new cases* (falls 30–46 %): Germany, Austria, Italy, Finland, Lithuania, South Africa, Slovakia, Bangladesh;
   - Greece (running total), Poland and Sweden (per period) were classified later by the catalog; Turkey: 3 days only.

   Consequence: "total cases" = SUM of daily values for the daily countries, but the LAST value (per region,
   then summed) for the cumulative ones; a "daily trend" for a cumulative country is the day-to-day difference.
   The classification must be COMPUTED per country (phase 3, catalog), not hand-written, and shown in the
   chart's explanation. (An earlier note here said "daily" from Bavaria alone: that was wrong in general.)
8. Days run from 2020-01-01 to 2022-12-31 (1,096 days in spatiotemporal).

## What the generated catalog found (`python -m backend.schema_sync`, 25 s, 27 Nov 2026)
The catalog (`data/catalog.json`) is computed from the graph. Highlights:

| Cuboid | Obs | Geography grain | Time | Countries with data | Notes |
|---|---:|---|---|---|---|
| spatiotemporal | 2.32 M | adm2 (7) / adm1 (13) | day | 20 | Deaths filled 86 % |
| weather | 1.34 M | adm2 (6) / adm1 (13) | day | 19 (no Netherlands) | + humidity, windspeed, thermal, precipitation |
| urbanicity | 1.57 M | adm2 | day | United States | + urbanicity subtype |
| airpollution | 158 k | adm1 | day | India, South Africa | + AQI band |
| vaccinehesitancy | 2.4 k | adm1 | day | 9 (incl. Germany, Japan, Canada) | Deaths empty |
| comorbidity / ethnicity / placeofdeath | 28 k / 7 k / 8 k | adm1 | month | United States | Confirmed empty: deaths only |
| occupation | 1.9 k | adm1 | day | Slovakia, Turkey, United States | |
| climate | 0 | | | | declared in the TBox, no dump |

**`Confirmed` semantics (spatiotemporal)**, computed from 3 regions per country:
*running total*: Afghanistan, Croatia, Denmark, Greece, India, Indonesia, Ireland, Netherlands, United States;
*per period*: Austria, Bangladesh, Finland, Germany, Italy, Lithuania, Poland, Slovakia, South Africa, Sweden;
*unknown*: Turkey (3 days of data).

**Semantics are per cuboid, not only per country.** United States `Confirmed` is a running total in
spatiotemporal and urbanicity but per-period in weather. So the catalog stores semantics per
(cuboid, measure, country), and the query builder must look them up that way.

**Names are not unique.** 3,832 Admin2 members carry only 2,567 distinct names (e.g. several "Logan County"),
so the entity linker must disambiguate by parent (state, country) and queries must select by ID.

## Speed (cold, single process, through `store/`)
| Query | Cold | Cached |
|---|---:|---:|
| All 20 countries, SUM(Confirmed), roll-up written as UNION of the two grain branches | 168 s | 0.00 s |
| Same with OPTIONAL + COALESCE roll-up | > 120 s (timed out) | |
| One region's daily series (filtered by name) | < 1 s | 0.00 s |

Whole-cuboid scans are too slow for a chat. So: the result cache (done, phase 2), plus pre-aggregated
country × day tables built once from the mirror (to decide in phase 3/4).

## Found while building the query builder (phase 4, 27–28 Nov 2026)
1. **Three value layouts** (measured per cuboid by `schema_sync`, from the sampled series):
   *single* (one observation per region and time member: spatiotemporal, weather, urbanicity);
   *split* (several observations with different values, to be summed: Slovakia's sub-regions, comorbidity
   by disease, ethnicity by race, occupation); *replicated* (the SAME count copied onto one observation per
   member of another dimension: **air pollution, one copy per pollutant**). Summing copies multiplied
   South Africa's cases six-fold; counted once, the air-pollution total equals the spatiotemporal total
   exactly (4,014,411).
2. **A typo in the TBox:** `cdw.ttl` line 395 says `qb4o:parentLevel covProperty:pollutants`; the declared
   level is `covProperty:pollutant`. `schema_sync` repairs it by rule and lists it under `repairs`.
3. **Pollutant names are long:** "Particulate Matter 2.5", "Nitrogen dioxide" ... (aliases needed: PM2.5, NO2).
4. **US county data is garbled at the start and ends early.** Los Angeles shows 193,576 cases on 2020-01-22
   and its maximum on 2020-04-08; the US series run from 2020-01-22 to **2021-06-10** only. So a running
   total is read as its value on the LAST day with data (not its maximum), and US answers after June 2021
   must say the data stops there. Monthly US totals for Jan–Feb 2020 (8.9 M, 23.4 M) are artefacts.

## Query speed after phase 4 (full mirror, cold; every repeat is ~0 s from the cache)
| Question | Cold |
|---|---:|
| Top 10 German states 2021 | 0.5 s |
| India monthly trend 2021 (running total) | 1.0 s |
| Italy monthly trend 2021 | 3.4 s |
| Germany vs Italy vs India 2021 | 4.1 s |
| PM2.5 band breakdown, South Africa | 2.0 s |
| US states Jan–Jun 2021 | 67 s |
| All 20 countries 2021 | 96 s |

What made the difference: joining **top-down** (country → regions → observations: 64.7 s → 4.3 s), and
reading a running total's latest value in **one pass** with a sortable `"date|value"` stamp (a version that
fetched the value again by its date took 14 hours for the US states).

## Found while building the language side (phase 5, 29 Nov 2026)
1. **Mixed grain also in non-geographic dimensions.** In the place-of-death cuboid an observation carries
   EITHER a subtype (Inpatient, Nursing home, Home of decedent ...) OR only a type (Other, Unknown). Grouping
   by type through the type property alone found 16,961 US deaths; the UNION of both branches finds 912,838
   (Healthcare 71.9 %, Homelike 26.2 %), matching the subtype totals exactly.
2. **Names are not unique:** ten US counties are called "Logan County", three "Ohio County". The linker asks
   which one is meant (and remembers the question, so "Logan County, Ohio" completes it); queries select
   counties by IRI.
3. **Labels with flaws in the data:** "Metroplitan" (sic), "Hot " (trailing space), "Andaluc\ufffda" (a lost
   character), "Agree to  vaccinate" (double spaces). Aliases map the usual spellings to them.
4. **Air-quality bands look evenly spread:** in South Africa each PM2.5 band holds about 17 % of the cases
   (six bands). That is unlike real air-quality data and may reflect how CovKG assigned the bands; worth
   checking against the paper before drawing conclusions from it.

## Testing the LLM (Groq, openai/gpt-oss-120b, 29 Nov 2026)
Eight paraphrased questions, rules alone vs rules + LLM, on the full mirror. The LLM wrote fluent, correct
prose, but it was confidently wrong in plausible ways, and each case became a guard rail with a test
(`tests/test_llm_guards.py`):

| What the LLM did | Guard rail |
|---|---|
| moved "India's infections month by month" to the air-pollution cuboid | a cuboid switch only with a dimension of that cuboid |
| "where was it worst in Europe during 2021" -> top 1 (the year counted as a number) | top_n only when the question holds a number other than a date |
| "last year" -> 2025 | a window entirely outside 2020-2022 is ignored; the rules read "last year" as 2022 |
| "worst-hit" -> deaths (Germany has none: empty answer) | the measure stays with the rules |
| read the sum of 5 bars as "cases reported across the country" | rankings no longer offer that sum |
| misstated a caveat; added "No caveats are noted" | plain caveat wording; prompt rules; filler sentences removed |
| wrote COVID‑19 with a non-breaking hyphen, so "19" failed the number check | COVID-19 is exempt from the check |

The number-grounding check caught invented numbers every time; it cannot catch a true number put in a false
sentence, which is why the facts given to the LLM are kept minimal. Cost: about 1,000 input tokens per question;
repeated questions are free (SQLite answer cache).

## Found while answering the paper's 13 competency queries (3 Dec 2026)
All 13 queries of the paper's Table 8 are asked in plain English in `tests/test_competency.py` and checked
against independently written SPARQL / pandas oracles on the real mirror (16 checks, all passing).
1. **Placeholders in every dimension.** Rows carry an EMPTY member (no name) for each level that does not apply:
   place-of-death rows with a subtype also carry an empty type; Slovakia's and Turkey's occupation rows carry an
   empty individual occupation. "Has a finer level" must mean "has a NAMED member at a finer level", or such rows
   are silently dropped (medical professions gave 0 instead of 124).
2. **Occupation data differs by country:** Slovakia and Turkey hold cases per day; the United States holds deaths
   per YEAR only (with an empty day). A day filter silently dropped every US row; yearly rows now count for whole
   years and the answer says so otherwise. No occupation data exists for Romania (the paper's Q2 example).
3. **Cuboids combine only through shared members.** Occupation and weather rows for Slovakia (Kosice) and Turkey
   (81 provinces) use the SAME region members and day members, with one weather row per region and day. So
   "cases among engineers on hot days" is answerable: an occupation record counts if ITS region had that class on
   ITS day (a drill-across). It is not answerable for US occupation deaths (dated per year: no day to match) or for
   any monthly cuboid (comorbidity, ethnicity, place of death). See "Combining data sets" below.
4. **436 US counties have no urbanicity class** and hold 17,960,823 of 32,351,028 cases (55.5%). Any split by a
   dimension now reports the unclassified remainder (also: 15.7% of 2021 deaths have no race).
5. **Vaccine hesitancy:** the "Confirmed" values count survey responses per answer; several countries recorded
   only "did not respond". Hesitancy is reported as the share of respondents, without non-answers.
6. **No population in CovKG:** members link to Wikidata (owl:sameAs); populations for 4,209 places were fetched
   once (`python -m backend.enrich_population`) and are always labelled as Wikidata figures.
7. **More label flaws:** "Ships? Engineers" (a lost apostrophe), shown as "Ships' Engineers".

## Combining data sets, and what each country records (3 Dec 2026)
1. **Each country records its own level of a dimension.** Occupation: the US names 273 individual occupations
   (deaths, per year); Slovakia only 52 minor groups (cases, per day); Turkey only 11 major groups (cases). The
   other levels hold empty placeholders, so "engineers" read as ten individual occupations matched NOTHING in
   Slovakia and the answer said "No cases were recorded": wrong. The catalog now stores, per cuboid, level and
   country, how many rows name a member there (`other_grain`, `python -m tools.add_other_grain`, 4 min).
   Member words are matched at the level the asked countries record (Slovakia: "Electrotechnology Engineers",
   "Engineering Professionals (excluding Electrotechnology)"), and a country without the level is left out and named.
2. **Countries without the measure.** Slovakia's occupation rows hold no deaths; Bangladesh's weather rows hold no
   deaths. A sum over nothing read "No deaths were recorded"; it now says the data holds no deaths for that country.
3. **Drill-across.** A condition from a weather, air-quality or urbanicity data set is applied as a sub-select of the
   DISTINCT (region, day) pairs with that class, joined on the same region and day members. A `FILTER EXISTS` gave
   the same numbers but ran once per row and took minutes; the sub-select takes about 1 s. Checked against
   independent SPARQL: Slovak engineers by temperature Warm 6, Very Frosty 3, Moderately Warm 2; Turkish
   professionals on Hot days 6. Kosice had no "Hot" day in the window: the answer says the cases fell on other days.
4. **A zero is checked.** When a combined question sums to 0, the same question over EVERY class tells "no record fell
   on such a day" (a true zero) from "the other data set holds nothing for those regions and days" (not checked).
5. **Typos vs phrases.** Fuzzy place matching read "as well" as Caswell County (North Carolina) and filtered the
   answer to it; a typo must now keep the word count and the first letter ("Slovakiain" -> Slovakia still works).

## Data integrity audit (phase 0, 19 Dec 2026)

Found while checking the comorbidity numbers; each finding has a rule in `mirror/audit.py` (docs/DESIGN_V2.md §2.6),
which writes a small quality graph (`…/graph/quality`) and the counts into `catalog.json` → `data_quality`.

- **Comorbidity records hold a total and its parts.** 17,868 of 27,846 records carry 2–10 death values: age groups plus
  the all-ages total, as an unordered list (Texas, influenza and pneumonia, Jan 2021: nine values summing to 5,962,
  and 5,962). In every one of them the largest value is at least the sum of the others; equal values were merged and
  cells of 1–9 suppressed, so the parts are incomplete. Rule: a record's count is its largest value. Before phase 0
  every comorbidity figure added all values, roughly doubling it.
- **Comorbidity conditions overlap.** One death certificate mentions several conditions. Conditions are reported as
  mentions, never added together; a share is "% of COVID deaths mentioning X", over the CDC place-of-death total
  for the same states and months (one place per death, same source family).
- **Occupation values leaked into the core case data.** 134 core records (Košice, Slovakia, Aug–Oct 2020, and 16
  Turkish provinces in Apr–Nov 2020) hold 2–3 values, one of them equal to an occupation value of that region and
  day (Košice, 25 Aug: 3 and 57; occupation 57). The weather copy has the same 134. Rule: drop the occupation value
  (88 records keep exactly one value); 46 records where every value also appears in the occupation data cannot be
  resolved and are quarantined.
- **Turkey's "core" cases are its occupation records.** On 587 of 589 single-valued province-days the core value
  equals the sum of that day's occupation rows; the whole series adds up to a few dozen cases. Turkey is left out of
  core case questions, and the answer says why.
- **Every US county running total starts with 78 garbled days.** 22 Jan – 8 Apr 2020 hold values from a later
  period (Los Angeles: 193,576 rising to 1,201,264), then the series restarts near zero on 9 Apr (425). Rule: values
  of a running total that would make it fall are quarantined (a short dip that recovers: the dip; a lasting fall:
  the earlier, higher values). Before phase 0 the window logic avoided most of this by taking the latest value, but
  a window starting or ending inside those 78 days was wrong.
- **Denmark: the same garbled start**, 42 days (26 Feb – 8 Apr 2020) in all 98 municipalities. Smaller falls
  elsewhere (Netherlands 0.8%, Afghanistan 1.6%, Croatia, Ireland) are quarantined by the same rule.
- **Overlap test** (median monthly sum ÷ CDC place-of-death deaths, US): comorbidity 2.41 (overlapping: about
  2.4 conditions per death certificate), race 0.86 (one race per death; CDC suppression explains the 14% gap).

**How the corrections were checked.**
- California 2020 cases: 5,882,986 before (with 2.7 million in February), 2,243,565 after, against roughly
  2.2 million reported for California by the end of 2020.
- Košice: after dropping the copied values, its daily series (6 a day in mid-September 2020) runs in step with
  its neighbours (Prešov 1–3, Bratislava 32–34) through the autumn wave; the dropped values (146–178 a day) would
  have made Košice five times Bratislava.
- Comorbidity: Texas, diabetes, January 2021 is 2,010 (the all-ages value of that record), not 4,017.
- Every changed answer, before and after: `data/answers_diff.txt` (`python -m benchmarks.answer_snapshot diff
  data/answers_before.json data/answers_after.json`).

**Cost.** The checks are written as `MINUS` anti-joins: a whole-US ranking takes 82.7 s against 82.0 s without
them (a per-row `FILTER NOT EXISTS` took 133.9 s). Pre-existing and unchanged: questions naming one region
(Košice: 5–10 minutes; Los Angeles County: over 15 minutes) scan the whole cuboid before applying the place,
which phase C (pre-aggregated tables) removes.
