# Phase A baseline: today's chatbot against the gold set

Generated 2026-12-20 17:10 by `python -m benchmarks.gold_eval report`. Gold set: `benchmarks/gold_set.py` (owner's 40 + 13 competency questions x 5 wordings).

## 1. Plan accuracy (parser only)

A plan is right when the outcome and every specified field match. Refusal items count here only for the outcome (the parser cannot refuse at query time; section 2 scores real refusals).

| Group | plan right (rules) | plan right (llm) |
|---|---|---|
| paraphrase | 4/15 (27%) | 5/15 (33%) |
| multiturn | 5/10 (50%) | 5/10 (50%) |
| cross | 1/10 (10%) | 1/10 (10%) |
| trap | 0/5 (0%) | 0/5 (0%) |
| competency | 35/65 (54%) | 38/65 (58%) |
| all | 45/105 (43%) | 49/105 (47%) |

Field accuracy (llm), over items that specify the field:

| Field | right |
|---|---|
| outcome | 86/105 (82%) |
| op | 74/91 (81%) |
| cuboids | 73/87 (84%) |
| measure | 61/63 (97%) |
| places | 62/67 (93%) |
| members | 1/3 (33%) |
| members_any | 13/17 (76%) |
| start | 71/74 (96%) |
| end | 65/74 (88%) |
| grain | 8/8 (100%) |
| group_by | 48/52 (92%) |
| top_n | 6/8 (75%) |
| per100k | 0/6 (0%) |

## 2. End-to-end answers (data store)

LLM: record; query timeout 300.0 s; 105/105 questions run.

| Group | outcome right | chart appropriate | caveat present | numbers grounded | timeouts / errors |
|---|---|---|---|---|---|
| paraphrase | 12/15 (80%) | 11/12 (92%) | 3/3 (100%) | 63/63 (100%) | 1 |
| multiturn | 9/10 (90%) | 7/9 (78%) | 1/1 (100%) | 42/42 (100%) | 0 |
| cross | 9/10 (90%) | 2/7 (29%) | 2/4 (50%) | 33/33 (100%) | 0 |
| trap | 3/5 (60%) | n/a | n/a | 7/7 (100%) | 0 |
| competency | 59/65 (91%) | 17/20 (85%) | 5/5 (100%) | 185/185 (100%) | 0 |
| all | 92/105 (88%) | 37/48 (77%) | 11/13 (85%) | 330/330 (100%) | 1 |

- **Hard traps refused with the right reason:** 9/12 (75%)
- **Answerable questions wrongly refused:** 7/90 (8%)
- **Latency:** median 1.6 s, 90th percentile 3.8 s, slowest 300.0 s

## 2b. Fully correct (plan right AND answer right)

Answerable: right plan, answered, right chart kind, warning present when required, every number grounded. Refusals / catalog / why: judged on the answer alone.

| Group | fully correct |
|---|---|
| paraphrase | 5/15 (33%) |
| multiturn | 6/10 (60%) |
| cross | 2/10 (20%) |
| trap | 3/5 (60%) |
| competency | 42/65 (65%) |
| all | 58/105 (55%) |

## 3. Release bar (docs/DESIGN_V2.md §9) vs baseline

| Metric | Bar | Baseline |
|---|---|---|
| Plan accuracy (paraphrases + multi-turn, llm) | >= 95% | 48/82 (59%) |
| Appropriate chart | >= 95% | 37/48 (77%) |
| Grounded narrative numbers | 100% | 330/330 (100%) |
| Hard traps refused | 100% | 9/12 (75%) |
| Numbers correct when the plan is right | 100% | real-data oracles: `pytest -m realdata` (21/21 at phase 0) |

## 3b. Hand review (things the automatic scores cannot see)

- O24, O25 and O14 lose the conversation or the question completely: the answer is about cases in Germany or California over 2020-2022, not what was asked. This is the most serious failure seen.
- O28's refusal is honest, but its reason is vague ("the weather data has no record for the regions and days"). The real reason is that US weather has no temperature at all, so it should say so and offer what can be answered.
- CQ2 (US engineers on hot days) is accepted as a refusal because the answer leads with "Not applied: temperature" and then gives the yearly total. Phase E should make the reason "US weather has no temperature".
- Narration is Claude Haiku 5.5 (70 answers; template text where facts were empty or the narrator's own check rejected a number). Its numbers are grounded, but it sometimes prints raw floats ("8289.0") and it often says plainly when the chart does not answer the question ("the chart does not show a metropolitan versus nonmetropolitan comparison"). That exposes a wrong plan honestly, but it is not an answer.
- O39 fails automatically, though its text is a correct refusal ("the 21 counts cannot be added together"): it still shows a table, and the strict rule needs a refusal without data. O38 shows why the rule stays strict: it says it cannot compare, then reports all 19,228,573 US cases as cases "among registered nurses".

## 4. Per question

| id | question | correct | plan | wrong fields | answer | notes |
|---|---|---|---|---|---|---|
| O01 | How many engineers caught COVID in Slovakia when it was scorching in 2020? | no | x | cuboids, members, members_any | ok answer | 'scorching' = Hot. Occupation data covers Aug-Oct 2020 only; Kosice had no Hot day then, a |
| O02 | total covid deahs in TX in Jan 2021 | no | x | measure, places | ok answer |  |
| O03 | What percentage of US COVID deaths in January 2021 mentioned heart disease? | no | x | op, members_any | ok answer | 'heart disease' is a homonym (ischemic / heart failure / circulatory): pick or ask. Share  |
| O04 | How many healthcare workers died of COVID in the US in 2020? | yes | ok |  | ok answer | Healthcare = ISCO 22 + 32. US occupation deaths are yearly. |
| O05 | Show me how monthly COVID cases moved in Italy across 2020. | yes | ok |  | ok answer | Owner's revision 20 Dec 2026: cases, not deaths (Italy has no deaths in CovKG), so a real  |
| O06 | Which 10 US states had the highest COVID death rate per 100k in 2020? | no | x | per100k | ok answer |  |
| O07 | Compare daily cases in NL and Germany during autumn 2020. | no | x | places | x error | Meteorological autumn Sep-Nov (an astronomical 22 Sep-21 Dec reading is also defensible). |
| O08 | Break down US COVID deaths by where people died—hospital, home, or nursing home— | yes | ok |  | ok answer |  |
| O09 | How do COVID deaths break down by race in California in late 2020? | no | x | start | ok answer | 'late 2020' = Sep-Dec (Oct-Dec also acceptable to a reader; scored on Sep-Dec). |
| O10 | What share of COVID deaths in Georgia involved diabetes in January 2021? | no | x | op, members | ok answer | Georgia the US state (comorbidity is US-only), not the country. |
| O11 | How many COVID cases were reported in New York in March 2020? | yes | x | outcome=answer | ok refuse | Falls inside the US garbled start (phase 0, F13): the data exists but was set aside, so th |
| O12 | wrost months for covid mortality in Califronia during 2020 | no | ok |  | x refuse |  |
| O13 | How hesitant were people in Denmark about taking the COVID vaccine in early 2021 | no | x | end | ok answer |  |
| O14 | What datasets and date ranges do you actually have for India? | no | x | outcome=answer | x answer chart x |  |
| O15 | What share of US COVID cases happened in big metro counties versus rural areas i | yes | ok |  | ok partial | 'big metro' is not a CovKG class (Metropolitan / Nonmetropolitan; subtypes medium/small me |
| O16 | Now add California and New York to that chart. | yes | ok |  | ok answer |  |
| O17 | Switch it to deaths per 100,000 people. | no | x | per100k | ok answer |  |
| O18 | Just show me the second half of the year. | no | x | start, per100k | ok answer |  |
| O19 | What about rural counties over the same period? | yes | ok |  | ok answer |  |
| O20 | Now show comorbidity mentions in Texas for that month instead. | yes | ok |  | ok answer | Drops the urbanicity filter and switches the measure to deaths (comorbidity holds deaths o |
| O21 | Only keep the top 5 conditions. | yes | ok |  | ok answer |  |
| O22 | Break that down by month. | no | x | end | ok answer |  |
| O23 | Now compare vaccine hesitancy across those same three countries. | yes | ok |  | ok answer | The month grain is dropped (hesitancy is a survey, not a series); Germany's survey ends 20 |
| O24 | Give me just the #1 state and number in plain text, no chart. | no | x | outcome=answer, measure, places, start, end, per100k | x answer chart x |  |
| O25 | Why did January 2021 spike so much? | yes | x | outcome=answer | ok answer chart x | No causes from outside CovKG (holidays, variants): describe what the data shows and say ca |
| O26 | How many COVID cases occurred among engineers in Slovakia on cold days in 2020? | no | x | cuboids | ok partial | 'cold' = the cold/frosty thermal classes; occupation covers Aug-Oct 2020 only. |
| O27 | How many COVID deaths were recorded in India on days with hazardous air quality  | yes | ok |  | ok answer |  |
| O28 | How many COVID cases occurred in US metropolitan counties on hot days in July 20 | yes | x | outcome=answer | ok refuse | US weather has no temperature. Nearest answerable: metro cases in July 2020 without the ho |
| O29 | For US states in July 2020, show COVID deaths mentioning respiratory diseases al | no | x | op, cuboids | ok partial chart x | Rainy share = county-days with Slight or High precipitation / all county-days, rolled up t |
| O30 | Compare COVID deaths by race and share of rainy days across US states in August  | no | x | op, cuboids, places | x refuse | Race (monthly, state) next to the state's rainy-day share for August. |
| O31 | In January 2021, show US state COVID deaths at home alongside each state's share | no | x | op, cuboids | ok partial chart x | Answerable: home deaths (placeofdeath, monthly, state) next to metro share of cases (count |
| O32 | For 2020 in the US, align state-level COVID deaths among healthcare occupations  | no | x | op, cuboids, members_any | ok partial chart x | US occupation deaths are yearly, so the rainy share is taken over the whole year (an align |
| O33 | Across US states in July 2020, is the share of rainy days correlated with COVID  | no | x | op, cuboids, per100k | ok answer chart x caveat x | Cross-sectional, about 50 states: Spearman, n, bootstrap CI; death rate per 100k. |
| O34 | Over time in India during 2020, did air pollution levels move together with mont | no | x | op | ok answer caveat x | Temporal correlation: no p-value, autocorrelation warning; n = months with data. |
| O35 | Across regions in Denmark, Germany, and the Netherlands, is vaccine hesitancy re | no | x | op, cuboids, per100k | ok answer chart x | Cross-sectional over ~33 regions (5 + 16 + 12): Spearman, n, bootstrap CI. |
| O36 | How many engineers died of COVID in the US on hot days in 2020? | yes | x | outcome=answer | ok partial | US occupation deaths are yearly and US weather has no temperature: the hot-day part cannot |
| O37 | Is air pollution correlated with COVID deaths across US states in 2020? | yes | x | outcome=answer | ok refuse |  |
| O38 | Compare COVID cases among registered nurses in the US versus Turkey in 2020. | no | x | outcome=answer | x answer | US occupation holds deaths only; Turkey names major groups only (no nurses). |
| O39 | If I add up all 21 comorbidity death counts in Texas in January 2021, how many u | no | x | outcome=answer | x answer | Apportioning trap: mentions overlap, the sum is not a count of people and CovKG has no per |
| O40 | Show daily county-level COVID cases in California for all of 2022. | yes | x | outcome=answer | ok refuse | US data ends 2021-06-10. |
| CQ1.1 | Which district had the most confirmed cases on January 1, 2021 in Bangladesh and | yes | ok |  | ok answer |  |
| CQ1.2 | Name the Bangladeshi district with the highest case count on 1 Jan 2021, and giv | yes | ok |  | ok answer |  |
| CQ1.3 | top district in bangladesh by covid cases on new years day 2021 + population | no | x | end, top_n | ok answer |  |
| CQ1.4 | On 2021-01-01, which district of Bangladesh reported the most COVID-19 infection | yes | ok |  | ok answer |  |
| CQ1.5 | What was Bangladesh's worst-hit district by confirmed cases on the first day of  | no | x | end, top_n | ok answer |  |
| CQ2.1 | What is the number of deaths among occupation Engineers in the United States in  | yes | x | outcome=answer | ok partial | Today's oracle answers the yearly total and says the temperature is not applied; either th |
| CQ2.2 | How many US engineers died of COVID in 2020 on hot days? | yes | x | outcome=answer | ok partial | Today's oracle answers the yearly total and says the temperature is not applied; either th |
| CQ2.3 | engineer deaths usa 2020 when it was hot | no | x | outcome=answer | x answer | Today's oracle answers the yearly total and says the temperature is not applied; either th |
| CQ2.4 | Count COVID deaths of engineers in America during 2020 at high temperatures. | yes | x | outcome=answer | ok partial | Today's oracle answers the yearly total and says the temperature is not applied; either th |
| CQ2.5 | In 2020, how many engineers in the United States died of COVID-19 on hot-weather | yes | x | outcome=answer | ok partial | Today's oracle answers the yearly total and says the temperature is not applied; either th |
| CQ3.1 | What disease comorbidity has the highest number of deaths during month December  | yes | ok |  | ok answer |  |
| CQ3.2 | Which underlying condition was mentioned on the most COVID death certificates in | yes | ok |  | ok answer |  |
| CQ3.3 | top comorbidity dec 2020 deaths | yes | ok |  | ok answer |  |
| CQ3.4 | In December 2020, what pre-existing condition appears most often among COVID dea | yes | ok |  | ok answer |  |
| CQ3.5 | Which disease co-occurred with the most COVID-19 deaths in the US in Dec 2020? | yes | ok |  | ok answer |  |
| CQ4.1 | How many confirmed cases are in urban areas compared to rural areas in the Unite | no | x | op | ok answer |  |
| CQ4.2 | Urban vs rural: which had more COVID infections in the US? | no | x | op | ok answer chart x |  |
| CQ4.3 | metro vs non-metro covid cases usa | no | x | op | ok answer chart x |  |
| CQ4.4 | Compare COVID-19 case totals between metropolitan and nonmetropolitan US countie | yes | ok |  | ok answer |  |
| CQ4.5 | Did American cities or the countryside report more COVID cases? | yes | ok |  | ok answer |  |
| CQ5.1 | Which countries have the strongest vaccine hesitancy for vaccines available afte | yes | ok |  | ok partial |  |
| CQ5.2 | Where were people most reluctant to take a vaccine that would only be available  | no | x | cuboids | ok answer chart x |  |
| CQ5.3 | most vaccine hesitant countries (vaccine after one year) | yes | ok |  | ok answer |  |
| CQ5.4 | Rank countries by hesitancy toward vaccines offered after one year. | yes | ok |  | ok answer |  |
| CQ5.5 | In which countries did the most respondents refuse a COVID vaccine available aft | yes | ok |  | ok answer |  |
| CQ6.1 | How many deaths occurred in homelike environments in month January of year 2021? | yes | ok |  | ok answer | Homelike (the type) or Home of decedent (its subtype, for a strict 'at home') both pass. |
| CQ6.2 | How many people died of COVID at home or in home-like settings in January 2021? | yes | ok |  | ok answer | Homelike (the type) or Home of decedent (its subtype, for a strict 'at home') both pass. |
| CQ6.3 | covid deaths at home jan 2021 | no | x | op | ok answer | Homelike (the type) or Home of decedent (its subtype, for a strict 'at home') both pass. |
| CQ6.4 | In January 2021, how many US COVID deaths happened in homelike places? | yes | ok |  | ok answer | Homelike (the type) or Home of decedent (its subtype, for a strict 'at home') both pass. |
| CQ6.5 | What was the number of COVID-19 deaths in homelike settings during Jan 2021? | yes | ok |  | ok answer | Homelike (the type) or Home of decedent (its subtype, for a strict 'at home') both pass. |
| CQ7.1 | What kind of thermal weather has most number of confirmed and/or death on Januar | yes | ok |  | ok answer |  |
| CQ7.2 | On 1 January 2021 in Feni (Chittagong, Bangladesh), which temperature class had  | no | x | outcome=refuse, cuboids | x refuse |  |
| CQ7.3 | feni bangladesh jan 1 2021 temperature type with most covid | yes | ok |  | ok answer |  |
| CQ7.4 | Which thermal category recorded the most COVID cases in Feni district on New Yea | no | x | end, group_by | ok answer |  |
| CQ7.5 | What was the temperature band with the highest COVID count in Feni, Bangladesh o | yes | ok |  | ok answer |  |
| CQ8.1 | What kind of humidity has most number of confirmed and/or death on January 1, 20 | yes | ok |  | ok answer |  |
| CQ8.2 | On 1 January 2021 in Feni, Bangladesh, which humidity class had the most COVID c | no | x | outcome=refuse, cuboids | x refuse |  |
| CQ8.3 | feni humidity with most covid cases jan 1 2021 | yes | ok |  | ok answer |  |
| CQ8.4 | Which humidity level saw the most infections in Feni district on 2021-01-01? | no | x | group_by | ok answer |  |
| CQ8.5 | In Feni (Chittagong) on New Year's Day 2021, what humidity band had the highest  | no | x | end | ok answer |  |
| CQ9.1 | What kind of wind has most number of confirmed and/or death on January 1, 2021 i | yes | ok |  | ok answer |  |
| CQ9.2 | On 1 January 2021 in Feni, Bangladesh, which wind-speed class had the most COVID | no | x | outcome=refuse, cuboids | x refuse |  |
| CQ9.3 | feni windspeed most covid jan 1 2021 | yes | ok |  | ok answer |  |
| CQ9.4 | Which wind category recorded the most infections in Feni district on 2021-01-01? | no | x | group_by | ok answer |  |
| CQ9.5 | In Feni (Chittagong) on New Year's Day 2021, what wind band had the highest case | no | x | end | ok answer |  |
| CQ10.1 | What kind of precipitation has most number of confirmed and/or death on January  | yes | ok |  | ok answer |  |
| CQ10.2 | On 1 January 2021 in Feni, Bangladesh, which rainfall class had the most COVID c | no | x | outcome=refuse, cuboids | x refuse |  |
| CQ10.3 | feni rain category most covid jan 1 2021 | yes | ok |  | ok answer |  |
| CQ10.4 | Which precipitation level saw the most infections in Feni district on 2021-01-01 | no | x | group_by | ok answer |  |
| CQ10.5 | In Feni (Chittagong) on New Year's Day 2021, what precipitation band had the hig | no | x | end | ok answer |  |
| CQ11.1 | How many patients died of Covid-19 in Asia in region of hazardous air pollution  | yes | ok |  | ok answer |  |
| CQ11.2 | How many COVID deaths were there in Asia in hazardous-air regions during 2020? | yes | ok |  | ok answer |  |
| CQ11.3 | asia covid deaths hazardous air quality 2020 | no | x | op | ok answer |  |
| CQ11.4 | Count 2020 COVID-19 deaths in Asian regions on days with hazardous air pollution | no | x | op, cuboids, places | x refuse |  |
| CQ11.5 | In 2020, how many people in Asia died of COVID where the air was hazardous? | yes | ok |  | ok answer |  |
| CQ12.1 | Which race has the most deaths in 2021? | yes | ok |  | ok answer |  |
| CQ12.2 | What racial group had the highest number of COVID deaths in 2021? | yes | ok |  | ok answer |  |
| CQ12.3 | race with most covid deaths 2021 | yes | ok |  | ok answer |  |
| CQ12.4 | In 2021, which race recorded the most COVID-19 deaths in the US? | yes | ok |  | ok answer |  |
| CQ12.5 | Rank races by COVID deaths in 2021: who is first? | yes | ok |  | ok answer |  |
| CQ13.1 | What is the total number of confirmed cases in medical professions? | yes | ok |  | ok answer |  |
| CQ13.2 | How many COVID cases were there among health professionals in total? | yes | ok |  | ok answer |  |
| CQ13.3 | total covid cases medical workers | yes | ok |  | ok answer |  |
| CQ13.4 | Count all confirmed COVID-19 infections in medical occupations. | no | x | op | ok answer |  |
| CQ13.5 | What is the overall case count for people working in medicine? | no | x | op, members_any | ok answer |  |
