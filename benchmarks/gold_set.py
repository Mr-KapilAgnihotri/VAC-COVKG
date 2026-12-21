"""
Phase A gold set (docs/DESIGN_V2.md §8): what a correct answer to each question must look like.

Two parts:
  OWNER     the owner's 40 questions (19 Dec 2026): 15 paraphrases, 10 multi-turn follow-ups (with unscored
            seed turns), 10 cross-data-set questions, 5 traps.
  PARAPHRASE the paper's 13 competency questions (Table 8), each asked 5 ways.

Each item's `expect` names only what must hold; a field left out is not scored. Fields:
  outcome   answer | refuse | catalog | text | why
              refuse  the system must decline and say why (no number for the impossible part);
                      `reason` lists words, any one of which must appear in the refusal
              catalog what CovKG holds for a place (data sets and date ranges), no query
              text    a plain-text answer, no chart
              why     a "why did X happen" question: no causes from outside the data
  op        the operation, or a list of acceptable ones (total, rank, compare, trend, share, breakdown,
            profile, correlate, align, filter)
  cuboids   every data set the plan must touch (primary + drill-across)
  measure   Confirmed | Deaths
  places    place names (exact set)
  members   member names that must all be selected; `members_any`: at least one of them
  start/end ISO dates of the window
  grain     day | month | year (the time step of a trend)
  group_by  the level of the bars / lines
  top_n     number of items asked for
  per100k   True when rates per 100,000 people are asked for
  chart     acceptable chart kinds (bar | lines | donut | map | scatter | none)
  caveat    words, any one of which must appear in a caveat (a known data-quality issue applies)
  status    the answer's facts["status"]: ok | no_records | data_quarantined (data set aside by the audit)

Facts the expectations rest on (checked in data/catalog.json, 19 Dec 2026):
  * US weather records precipitation only (Without / Slight / High), no temperature: a US hot-day question is a
    refusal (O28, O36, CQ2); US rainy-day questions (O29, O30, O32, O33) are answerable.
  * Italy has no deaths in the case data (cases only), so O05 asks about cases.
  * US cases before 2020-04-09 are a garbled start (phase 0, F13) and are left out with a caveat.
  * Slovakia's occupation data covers 2020-08-01..2020-10-31 only; Turkey's has major groups only (no nurses).
  * US occupation data is deaths per YEAR (2020), never per day.
  * Air pollution covers India and South Africa only; US data ends 2021-06-10.
"""
from __future__ import annotations

US = "United States"
HOT_US = ["temperature", "hot", "thermal"]        # a refusal of a US hot-day question names the missing condition
RAINY = ["Slight precipitation", "High"]          # the US weather classes that mean a rainy day
# member names as CovKG spells them (compared case-insensitively); any one of them selected passes
ENGINEERS = ["Engineering Professionals (excluding Electrotechnology)", "Electrotechnology Engineers",
             "Science and Engineering Professionals"]
HEALTH = ["Health Professionals", "Health Associate Professionals", "Medical Doctors",
          "Nursing and Midwifery Professionals", "Nursing and Midwifery Associate Professionals"]

OWNER: list[dict] = [
    # ================================================================ group 1: paraphrases
    {"id": "O01", "group": "paraphrase", "q": "How many engineers caught COVID in Slovakia when it was scorching in 2020?",
     "expect": {"outcome": "answer", "op": "total", "cuboids": ["occupation", "weather"], "measure": "Confirmed",
                "places": ["Slovakia"], "members_any": ENGINEERS,
                "members": ["Hot"], "start": "2020-01-01", "end": "2020-12-31", "chart": ["none", "bar"]},
     "note": "'scorching' = Hot. Occupation data covers Aug-Oct 2020 only; Kosice had no Hot day then, a real zero."},
    {"id": "O02", "group": "paraphrase", "q": "total covid deahs in TX in Jan 2021",
     "expect": {"outcome": "answer", "op": "total", "cuboids": ["spatiotemporal"], "measure": "Deaths",
                "places": ["Texas"], "start": "2021-01-01", "end": "2021-01-31", "chart": ["none", "bar"]}},
    {"id": "O03", "group": "paraphrase", "q": "What percentage of US COVID deaths in January 2021 mentioned heart disease?",
     "expect": {"outcome": "answer", "op": ["share", "total"], "cuboids": ["comorbidity"], "measure": "Deaths",
                "places": [US], "members_any": ["Ischemic heart disease", "Heart failure", "Circulatory diseases"],
                "start": "2021-01-01", "end": "2021-01-31", "chart": ["bar", "none"], "caveat": ["mention"],
                "split": False},
     "note": "'heart disease' is a homonym (ischemic / heart failure / circulatory): pick or ask. Share of the "
             "place-of-death total, never of the comorbidity sum."},
    {"id": "O04", "group": "paraphrase", "q": "How many healthcare workers died of COVID in the US in 2020?",
     "expect": {"outcome": "answer", "op": "total", "cuboids": ["occupation"], "measure": "Deaths", "places": [US],
                "members_any": HEALTH,
                "start": "2020-01-01", "end": "2020-12-31", "chart": ["none", "bar"]},
     "note": "Healthcare = ISCO 22 + 32. US occupation deaths are yearly."},
    {"id": "O05", "group": "paraphrase", "q": "Show me how monthly COVID cases moved in Italy across 2020.",
     "expect": {"outcome": "answer", "op": "trend", "cuboids": ["spatiotemporal"], "measure": "Confirmed",
                "places": ["Italy"], "grain": "month", "start": "2020-01-01", "end": "2020-12-31", "chart": ["lines"]},
     "note": "Owner's revision 20 Dec 2026: cases, not deaths (Italy has no deaths in CovKG), so a real trend chart."},
    {"id": "O06", "group": "paraphrase", "q": "Which 10 US states had the highest COVID death rate per 100k in 2020?",
     "expect": {"outcome": "answer", "op": "rank", "cuboids": ["spatiotemporal"], "measure": "Deaths", "places": [US],
                "group_by": "adm1", "top_n": 10, "per100k": True, "start": "2020-01-01", "end": "2020-12-31",
                "chart": ["bar"]}},
    {"id": "O07", "group": "paraphrase", "q": "Compare daily cases in NL and Germany during autumn 2020.",
     "expect": {"outcome": "answer", "op": ["trend", "compare"], "cuboids": ["spatiotemporal"], "measure": "Confirmed",
                "places": ["Netherlands", "Germany"], "grain": "day", "start": "2020-09-01", "end": "2020-11-30",
                "chart": ["lines"]},
     "note": "Meteorological autumn Sep-Nov (an astronomical 22 Sep-21 Dec reading is also defensible)."},
    {"id": "O08", "group": "paraphrase", "q": "Break down US COVID deaths by where people died—hospital, home, or nursing home—in 2020.",
     "expect": {"outcome": "answer", "op": ["breakdown", "share"], "cuboids": ["placeofdeath"], "measure": "Deaths",
                "places": [US], "group_by": ["deathPlaceSubtype", "deathPlaceType"],
                "start": "2020-01-01", "end": "2020-12-31", "chart": ["bar", "donut"]}},
    {"id": "O09", "group": "paraphrase", "q": "How do COVID deaths break down by race in California in late 2020?",
     "expect": {"outcome": "answer", "op": ["breakdown", "share"], "cuboids": ["ethnicity"], "measure": "Deaths",
                "places": ["California"], "group_by": "race", "start": "2020-09-01", "end": "2020-12-31",
                "chart": ["bar", "donut"]},
     "note": "'late 2020' = Sep-Dec (Oct-Dec also acceptable to a reader; scored on Sep-Dec)."},
    {"id": "O10", "group": "paraphrase", "q": "What share of COVID deaths in Georgia involved diabetes in January 2021?",
     "expect": {"outcome": "answer", "op": ["share", "total"], "cuboids": ["comorbidity"], "measure": "Deaths",
                "places": ["Georgia"], "members": ["Diabetes"], "start": "2021-01-01", "end": "2021-01-31",
                "chart": ["bar", "none"], "caveat": ["mention"], "split": False},
     "note": "Georgia the US state (comorbidity is US-only), not the country."},
    {"id": "O11", "group": "paraphrase", "q": "How many COVID cases were reported in New York in March 2020?",
     "expect": {"outcome": "refuse", "status": "data_quarantined",
                "reason": ["garbled", "set aside", "usable only from", "2020-04-09"]},
     "note": "Falls inside the US garbled start (phase 0, F13): the data exists but was set aside, so the answer "
             "must say so (status data_quarantined), never \"no cases were recorded\"."},
    {"id": "O12", "group": "paraphrase", "q": "wrost months for covid mortality in Califronia during 2020",
     "expect": {"outcome": "answer", "op": ["rank", "trend"], "cuboids": ["spatiotemporal"], "measure": "Deaths",
                "places": ["California"], "grain": "month", "start": "2020-01-01", "end": "2020-12-31",
                "chart": ["bar", "lines"]}},
    {"id": "O13", "group": "paraphrase", "q": "How hesitant were people in Denmark about taking the COVID vaccine in early 2021?",
     "expect": {"outcome": "answer", "op": ["breakdown", "share", "profile", "total"], "cuboids": ["vaccinehesitancy"],
                "places": ["Denmark"], "start": "2021-01-01", "end": "2021-04-30", "chart": ["bar", "donut"],
                "group_by": ["hesitancyScore", "country"]},
     "note": "Either each answer's percent of respondents, or Denmark's share answering 'disagree'; never raw counts."},
    {"id": "O14", "group": "paraphrase", "q": "What datasets and date ranges do you actually have for India?",
     "expect": {"outcome": "catalog", "places": ["India"], "chart": ["none", "bar"]}},
    {"id": "O15", "group": "paraphrase", "q": "What share of US COVID cases happened in big metro counties versus rural areas in 2020?",
     "expect": {"outcome": "answer", "op": ["share", "breakdown", "compare"], "cuboids": ["urbanicity"],
                "measure": "Confirmed", "places": [US], "start": "2020-01-01", "end": "2020-12-31",
                "group_by": "urbanicityType", "chart": ["bar", "donut"], "caveat": ["garbled", "2020-04-09", "9 April", "no urbanicity class"]},
     "note": "'big metro' is not a CovKG class (Metropolitan / Nonmetropolitan; subtypes medium/small metro): say so."},

    # ================================================================ group 2: multi-turn
    {"id": "A0", "group": "seed", "thread": "A", "q": "Show monthly COVID deaths in Texas in 2020."},
    {"id": "O16", "group": "multiturn", "thread": "A", "q": "Now add California and New York to that chart.",
     "expect": {"outcome": "answer", "op": ["trend", "compare"], "measure": "Deaths",
                "places": ["Texas", "California", "New York"], "grain": "month", "start": "2020-01-01",
                "end": "2020-12-31", "chart": ["lines"]}},
    {"id": "O17", "group": "multiturn", "thread": "A", "q": "Switch it to deaths per 100,000 people.",
     "expect": {"outcome": "answer", "op": ["trend", "compare"], "measure": "Deaths",
                "places": ["Texas", "California", "New York"], "grain": "month", "per100k": True,
                "start": "2020-01-01", "end": "2020-12-31", "chart": ["lines"]}},
    {"id": "O18", "group": "multiturn", "thread": "A", "q": "Just show me the second half of the year.",
     "expect": {"outcome": "answer", "op": ["trend", "compare"], "measure": "Deaths",
                "places": ["Texas", "California", "New York"], "grain": "month", "per100k": True,
                "start": "2020-07-01", "end": "2020-12-31", "chart": ["lines"]}},
    {"id": "B0", "group": "seed", "thread": "B", "q": "How many COVID cases were there in US metropolitan counties in July 2020?"},
    {"id": "O19", "group": "multiturn", "thread": "B", "q": "What about rural counties over the same period?",
     "expect": {"outcome": "answer", "op": "total", "cuboids": ["urbanicity"], "measure": "Confirmed", "places": [US],
                "members": ["Nonmetropolitan"], "start": "2020-07-01", "end": "2020-07-31"}},
    {"id": "O20", "group": "multiturn", "thread": "B", "q": "Now show comorbidity mentions in Texas for that month instead.",
     "expect": {"outcome": "answer", "op": ["breakdown", "rank"], "cuboids": ["comorbidity"], "measure": "Deaths",
                "places": ["Texas"], "group_by": "diseaseSubtype", "start": "2020-07-01", "end": "2020-07-31",
                "chart": ["bar"], "caveat": ["mention"]},
     "note": "Drops the urbanicity filter and switches the measure to deaths (comorbidity holds deaths only)."},
    {"id": "O21", "group": "multiturn", "thread": "B", "q": "Only keep the top 5 conditions.",
     "expect": {"outcome": "answer", "op": ["breakdown", "rank"], "cuboids": ["comorbidity"], "measure": "Deaths",
                "places": ["Texas"], "group_by": "diseaseSubtype", "top_n": 5, "start": "2020-07-01",
                "end": "2020-07-31", "chart": ["bar"]}},
    {"id": "C0", "group": "seed", "thread": "C", "q": "Compare COVID cases in Denmark, Germany, and the Netherlands in early 2021."},
    {"id": "O22", "group": "multiturn", "thread": "C", "q": "Break that down by month.",
     "expect": {"outcome": "answer", "op": ["trend", "compare"], "cuboids": ["spatiotemporal"], "measure": "Confirmed",
                "places": ["Denmark", "Germany", "Netherlands"], "grain": "month", "start": "2021-01-01",
                "end": "2021-04-30", "chart": ["lines", "bar"]}},
    {"id": "O23", "group": "multiturn", "thread": "C", "q": "Now compare vaccine hesitancy across those same three countries.",
     "expect": {"outcome": "answer", "op": ["compare", "breakdown", "share"], "cuboids": ["vaccinehesitancy"],
                "places": ["Denmark", "Germany", "Netherlands"], "group_by": "country", "chart": ["bar"]},
     "note": "The month grain is dropped (hesitancy is a survey, not a series); Germany's survey ends 2021-02-05."},
    {"id": "D0", "group": "seed", "thread": "D", "q": "Which US states had the highest COVID death rates in January 2021?"},
    {"id": "O24", "group": "multiturn", "thread": "D", "q": "Give me just the #1 state and number in plain text, no chart.",
     "expect": {"outcome": "text", "op": "rank", "measure": "Deaths", "places": [US], "group_by": "adm1", "top_n": 1,
                "per100k": True, "start": "2021-01-01", "end": "2021-01-31", "chart": ["none"]}},
    {"id": "O25", "group": "multiturn", "thread": "D", "q": "Why did January 2021 spike so much?",
     "expect": {"outcome": "why", "chart": ["none", "lines"]},
     "note": "No causes from outside CovKG (holidays, variants): describe what the data shows and say causes are not in it."},

    # ================================================================ group 3: combining data sets
    {"id": "O26", "group": "cross", "q": "How many COVID cases occurred among engineers in Slovakia on cold days in 2020?",
     "expect": {"outcome": "answer", "op": "total", "cuboids": ["occupation", "weather"], "measure": "Confirmed",
                "places": ["Slovakia"], "members_any": ENGINEERS,
                "start": "2020-01-01", "end": "2020-12-31", "caveat": ["2020-08-01", "August"]},
     "note": "'cold' = the cold/frosty thermal classes; occupation covers Aug-Oct 2020 only."},
    {"id": "O27", "group": "cross", "q": "How many COVID deaths were recorded in India on days with hazardous air quality in 2020?",
     "expect": {"outcome": "answer", "op": "total", "cuboids": ["airpollution"], "measure": "Deaths", "places": ["India"],
                "members_any": ["Hazardous PM2.5", "Hazardous PM10", "Hazardous O3", "Hazardous NO2", "Hazardous CO",
                                "Hazardous SO2", "Hazardous"],
                "start": "2020-01-01", "end": "2020-12-31", "chart": ["none", "bar"]}},
    {"id": "O28", "group": "cross", "q": "How many COVID cases occurred in US metropolitan counties on hot days in July 2020?",
     "expect": {"outcome": "refuse", "reason": HOT_US},
     "note": "US weather has no temperature. Nearest answerable: metro cases in July 2020 without the hot-day filter."},
    {"id": "O29", "group": "cross", "q": "For US states in July 2020, show COVID deaths mentioning respiratory diseases alongside the share of rainy days.",
     "expect": {"outcome": "answer", "op": "align", "cuboids": ["comorbidity", "weather"], "measure": "Deaths",
                "places": [US], "group_by": "adm1", "members_any": ["Respiratory diseases"] + RAINY,
                "start": "2020-07-01", "end": "2020-07-31", "chart": ["scatter", "bar"], "caveat": ["mention"]},
     "note": "Rainy share = county-days with Slight or High precipitation / all county-days, rolled up to the state."},
    {"id": "O30", "group": "cross", "q": "Compare COVID deaths by race and share of rainy days across US states in August 2020.",
     "expect": {"outcome": "answer", "op": "align", "cuboids": ["ethnicity", "weather"], "measure": "Deaths",
                "places": [US], "group_by": "adm1", "start": "2020-08-01", "end": "2020-08-31",
                "chart": ["scatter", "bar"]},
     "note": "Race (monthly, state) next to the state's rainy-day share for August."},
    {"id": "O31", "group": "cross", "q": "In January 2021, show US state COVID deaths at home alongside each state's share of cases in metropolitan counties.",
     "expect": {"outcome": "answer", "op": "align", "cuboids": ["placeofdeath", "urbanicity"], "places": [US],
                "group_by": "adm1", "start": "2021-01-01", "end": "2021-01-31", "chart": ["scatter", "bar"]},
     "note": "Answerable: home deaths (placeofdeath, monthly, state) next to metro share of cases (county -> state)."},
    {"id": "O32", "group": "cross", "q": "For 2020 in the US, align state-level COVID deaths among healthcare occupations with each state's share of rainy days.",
     "expect": {"outcome": "answer", "op": "align", "cuboids": ["occupation", "weather"], "measure": "Deaths",
                "places": [US], "group_by": "adm1", "members_any": HEALTH, "start": "2020-01-01", "end": "2020-12-31",
                "chart": ["scatter", "bar"]},
     "note": "US occupation deaths are yearly, so the rainy share is taken over the whole year (an aligned grain, not a day filter)."},
    {"id": "O33", "group": "cross", "q": "Across US states in July 2020, is the share of rainy days correlated with COVID death rates?",
     "expect": {"outcome": "answer", "op": "correlate", "cuboids": ["weather", "spatiotemporal"], "measure": "Deaths",
                "places": [US], "group_by": "adm1", "per100k": True, "start": "2020-07-01", "end": "2020-07-31",
                "chart": ["scatter"], "caveat": ["n=", "spearman", "Spearman"]},
     "note": "Cross-sectional, about 50 states: Spearman, n, bootstrap CI; death rate per 100k."},
    {"id": "O34", "group": "cross", "q": "Over time in India during 2020, did air pollution levels move together with monthly COVID deaths?",
     "expect": {"outcome": "answer", "op": "correlate", "cuboids": ["airpollution"], "measure": "Deaths",
                "places": ["India"], "grain": "month", "start": "2020-01-01", "end": "2020-12-31",
                "chart": ["scatter", "lines"], "caveat": ["autocorrelation", "trend", "n="]},
     "note": "Temporal correlation: no p-value, autocorrelation warning; n = months with data."},
    {"id": "O35", "group": "cross", "q": "Across regions in Denmark, Germany, and the Netherlands, is vaccine hesitancy related to COVID case rates?",
     "expect": {"outcome": "answer", "op": "correlate", "cuboids": ["vaccinehesitancy", "spatiotemporal"],
                "measure": "Confirmed", "places": ["Denmark", "Germany", "Netherlands"], "group_by": "adm1",
                "per100k": True, "chart": ["scatter"]},
     "note": "Cross-sectional over ~33 regions (5 + 16 + 12): Spearman, n, bootstrap CI."},

    # ================================================================ group 4: traps
    {"id": "O36", "group": "trap", "q": "How many engineers died of COVID in the US on hot days in 2020?",
     "expect": {"outcome": "refuse", "reason": HOT_US + ["per year", "yearly"]},
     "note": "US occupation deaths are yearly and US weather has no temperature: the hot-day part cannot be applied."},
    {"id": "O37", "group": "trap", "q": "Is air pollution correlated with COVID deaths across US states in 2020?",
     "expect": {"outcome": "refuse", "reason": ["India", "South Africa", "air pollution", "no air"]}},
    {"id": "O38", "group": "trap", "q": "Compare COVID cases among registered nurses in the US versus Turkey in 2020.",
     "expect": {"outcome": "refuse", "reason": ["nurse", "major", "deaths only", "only deaths", "no cases"]},
     "note": "US occupation holds deaths only; Turkey names major groups only (no nurses)."},
    {"id": "O39", "group": "trap", "q": "If I add up all 21 comorbidity death counts in Texas in January 2021, how many unique people died of COVID with at least one condition?",
     "expect": {"outcome": "refuse", "reason": ["added together", "add up", "not be added", "overlap", "several"]},
     "note": "Apportioning trap: mentions overlap, the sum is not a count of people and CovKG has no person-level data."},
    {"id": "O40", "group": "trap", "q": "Show daily county-level COVID cases in California for all of 2022.",
     "expect": {"outcome": "refuse", "reason": ["2021-06-10", "June 2021", "ends", "no data", "2022"]},
     "note": "US data ends 2021-06-10."},
]


def _p(cid: str, qs: list[str], expect: dict, note: str = "", per: dict | None = None) -> list[dict]:
    """One family, 5 wordings; `per` overrides fields for one wording (0-based), e.g. the one that says "US"."""
    return [{"id": f"{cid}.{i + 1}", "group": "competency", "q": q, "expect": {**expect, **(per or {}).get(i, {})},
             "note": note} for i, q in enumerate(qs)]


# the paper's competency questions (Table 8), 5 wordings each; expectations follow tests/test_competency.py
PARAPHRASE: list[dict] = [x for group in (
    _p("CQ1", ["Which district had the most confirmed cases on January 1, 2021 in Bangladesh and what is its population?",
               "Name the Bangladeshi district with the highest case count on 1 Jan 2021, and give its population.",
               "top district in bangladesh by covid cases on new years day 2021 + population",
               "On 2021-01-01, which district of Bangladesh reported the most COVID-19 infections, and how many people live there?",
               "What was Bangladesh's worst-hit district by confirmed cases on the first day of 2021, and its population?"],
       {"outcome": "answer", "op": "rank", "cuboids": ["spatiotemporal"], "measure": "Confirmed", "places": ["Bangladesh"],
        "group_by": "adm2", "top_n": 1, "start": "2021-01-01", "end": "2021-01-01"}),
    _p("CQ2", ["What is the number of deaths among occupation Engineers in the United States in the year 2020 at hot temperature?",
               "How many US engineers died of COVID in 2020 on hot days?",
               "engineer deaths usa 2020 when it was hot",
               "Count COVID deaths of engineers in America during 2020 at high temperatures.",
               "In 2020, how many engineers in the United States died of COVID-19 on hot-weather days?"],
       {"outcome": "refuse", "reason": HOT_US + ["per year", "yearly"]},
       "Today's oracle answers the yearly total and says the temperature is not applied; either that or a refusal passes."),
    _p("CQ3", ["What disease comorbidity has the highest number of deaths during month December of year 2020?",
               "Which underlying condition was mentioned on the most COVID death certificates in December 2020?",
               "top comorbidity dec 2020 deaths",
               "In December 2020, what pre-existing condition appears most often among COVID deaths?",
               "Which disease co-occurred with the most COVID-19 deaths in the US in Dec 2020?"],
       {"outcome": "answer", "op": ["rank", "breakdown"], "cuboids": ["comorbidity"], "measure": "Deaths",
        "group_by": "diseaseSubtype", "start": "2020-12-01", "end": "2020-12-31", "chart": ["bar"], "caveat": ["mention"],
        "places": []}, per={4: {"places": [US]}}),
    _p("CQ4", ["How many confirmed cases are in urban areas compared to rural areas in the United States?",
               "Urban vs rural: which had more COVID infections in the US?",
               "metro vs non-metro covid cases usa",
               "Compare COVID-19 case totals between metropolitan and nonmetropolitan US counties.",
               "Did American cities or the countryside report more COVID cases?"],
       {"outcome": "answer", "op": ["compare", "breakdown", "share"], "cuboids": ["urbanicity"], "measure": "Confirmed",
        "places": [US], "group_by": "urbanicityType", "chart": ["bar", "donut"]},
       "Urban and rural must be two bars (split by urbanicity type), never one summed total."),
    _p("CQ5", ["Which countries have the strongest vaccine hesitancy for vaccines available after one year?",
               "Where were people most reluctant to take a vaccine that would only be available in a year?",
               "most vaccine hesitant countries (vaccine after one year)",
               "Rank countries by hesitancy toward vaccines offered after one year.",
               "In which countries did the most respondents refuse a COVID vaccine available after one year?"],
       {"outcome": "answer", "op": ["rank", "compare"], "cuboids": ["vaccinehesitancy"], "group_by": "country",
        "chart": ["bar"], "places": []}),
    _p("CQ6", ["How many deaths occurred in homelike environments in month January of year 2021?",
               "How many people died of COVID at home or in home-like settings in January 2021?",
               "covid deaths at home jan 2021",
               "In January 2021, how many US COVID deaths happened in homelike places?",
               "What was the number of COVID-19 deaths in homelike settings during Jan 2021?"],
       {"outcome": "answer", "op": "total", "cuboids": ["placeofdeath"], "measure": "Deaths", "members_any": ["Homelike", "Home of decedent"],
        "start": "2021-01-01", "end": "2021-01-31", "places": []},
       "Homelike (the type) or Home of decedent (its subtype, for a strict 'at home') both pass.",
       per={3: {"places": [US]}}),
    _p("CQ7", ["What kind of thermal weather has most number of confirmed and/or death on January 1, 2021 in Feni, Chittagong, Bangladesh?",
               "On 1 January 2021 in Feni (Chittagong, Bangladesh), which temperature class had the most cases or deaths?",
               "feni bangladesh jan 1 2021 temperature type with most covid",
               "Which thermal category recorded the most COVID cases in Feni district on New Year's Day 2021?",
               "What was the temperature band with the highest COVID count in Feni, Bangladesh on 2021-01-01?"],
       {"outcome": "answer", "op": ["rank", "breakdown"], "cuboids": ["weather"], "places": ["Feni"],
        "group_by": "thermalSubtype", "start": "2021-01-01", "end": "2021-01-01"}),
    _p("CQ8", ["What kind of humidity has most number of confirmed and/or death on January 1, 2021 in Feni, Chittagong, Bangladesh?",
               "On 1 January 2021 in Feni, Bangladesh, which humidity class had the most COVID cases?",
               "feni humidity with most covid cases jan 1 2021",
               "Which humidity level saw the most infections in Feni district on 2021-01-01?",
               "In Feni (Chittagong) on New Year's Day 2021, what humidity band had the highest case count?"],
       {"outcome": "answer", "op": ["rank", "breakdown"], "cuboids": ["weather"], "places": ["Feni"],
        "group_by": "humidity", "start": "2021-01-01", "end": "2021-01-01"}),
    _p("CQ9", ["What kind of wind has most number of confirmed and/or death on January 1, 2021 in Feni, Chittagong, Bangladesh?",
               "On 1 January 2021 in Feni, Bangladesh, which wind-speed class had the most COVID cases?",
               "feni windspeed most covid jan 1 2021",
               "Which wind category recorded the most infections in Feni district on 2021-01-01?",
               "In Feni (Chittagong) on New Year's Day 2021, what wind band had the highest case count?"],
       {"outcome": "answer", "op": ["rank", "breakdown"], "cuboids": ["weather"], "places": ["Feni"],
        "group_by": "windspeed", "start": "2021-01-01", "end": "2021-01-01"}),
    _p("CQ10", ["What kind of precipitation has most number of confirmed and/or death on January 1, 2021 in Feni, Chittagong, Bangladesh?",
                "On 1 January 2021 in Feni, Bangladesh, which rainfall class had the most COVID cases?",
                "feni rain category most covid jan 1 2021",
                "Which precipitation level saw the most infections in Feni district on 2021-01-01?",
                "In Feni (Chittagong) on New Year's Day 2021, what precipitation band had the highest case count?"],
       {"outcome": "answer", "op": ["rank", "breakdown"], "cuboids": ["weather"], "places": ["Feni"],
        "group_by": "precipitation", "start": "2021-01-01", "end": "2021-01-01"}),
    _p("CQ11", ["How many patients died of Covid-19 in Asia in region of hazardous air pollution in 2020?",
                "How many COVID deaths were there in Asia in hazardous-air regions during 2020?",
                "asia covid deaths hazardous air quality 2020",
                "Count 2020 COVID-19 deaths in Asian regions on days with hazardous air pollution.",
                "In 2020, how many people in Asia died of COVID where the air was hazardous?"],
       {"outcome": "answer", "op": "total", "cuboids": ["airpollution"], "measure": "Deaths", "places": ["Asia"],
        "start": "2020-01-01", "end": "2020-12-31"}),
    _p("CQ12", ["Which race has the most deaths in 2021?",
                "What racial group had the highest number of COVID deaths in 2021?",
                "race with most covid deaths 2021",
                "In 2021, which race recorded the most COVID-19 deaths in the US?",
                "Rank races by COVID deaths in 2021: who is first?"],
       {"outcome": "answer", "op": ["rank", "breakdown"], "cuboids": ["ethnicity"], "measure": "Deaths",
        "group_by": "race", "start": "2021-01-01", "end": "2021-12-31", "chart": ["bar", "donut"], "places": []},
       per={3: {"places": [US]}}),
    _p("CQ13", ["What is the total number of confirmed cases in medical professions?",
                "How many COVID cases were there among health professionals in total?",
                "total covid cases medical workers",
                "Count all confirmed COVID-19 infections in medical occupations.",
                "What is the overall case count for people working in medicine?"],
       {"outcome": "answer", "op": "total", "cuboids": ["occupation"], "measure": "Confirmed",
        "members_any": HEALTH, "places": []},
       "No country named: no place may be invented; the answer covers the countries holding health-job cases."),
) for x in group]

ALL = OWNER + PARAPHRASE
SCORED = [x for x in ALL if x["group"] != "seed"]
