"""
EXPLAIN THE PREVIOUS CHART: "what does this chart show?", "explain this map".

Such a question is about the conversation, not about the data: it needs no new
query and no new chart. The answer is built from what the previous turn
remembered (memory.Turn.answer): its operation, chart title, computed facts
and answer text, plus a fixed "how to read this chart" guide per operation.

    is_explain_request(question)  -> bool         (used by nlu.rule_slots)
    explain(question, last)       -> (text, facts) (used by the orchestrator)

The guide is written by hand, so it is always correct; the language model (if on)
may re-word guide + facts, and the usual number-grounding check still applies.
"""
from __future__ import annotations

import re

_ASK = r"(explain\w*|interpret\w*|meaning|mean|means|denote[sd]?|represent\w*|describe|understand|read|tell me about|show(s|n|ing)?|say(s|ing)?|telling|indicate\w*)"
_THING = r"(chart|graph|map|plot|visual\w*|figure|diagram|picture|image|graphic|answer|result|output)s?"
_POINTER = r"(this|that|the|above|previous|last|your|these|those)"
# "explain this leipzig chart", "what does the map denote", "how do I read this graph"
EXPLAIN_RE = re.compile(
    rf"\b{_ASK}\b.*\b{_POINTER}\s+(\w+\s+){{0,2}}{_THING}\b"
    rf"|\b{_POINTER}\s+(\w+\s+){{0,2}}{_THING}\b.*\b{_ASK}\b"
    rf"|^\s*(please\s+|can you\s+|could you\s+(please\s+)?)?(explain|interpret)(\s+(it|this|that)(\s+to me)?)?\s*(please)?[?.!]*\s*$"
    rf"|\bwhat does (it|this|that) (mean|show|denote|tell( me| us)?)\b"
    rf"|\bhow (do|should|can|to) (i |we )?read\b"
    rf"|\bwhat (does|do|is|are) .{{1,40}}\b(mean|means|stand for|stands for|denote|denotes)\b"
    rf"|\b(no|not|without|don'?t want|donot want|do not want)( an?| any)?( other| new| another)? (visual|chart|graph|plot)s?\b"
)


def is_explain_request(question: str) -> bool:
    q = question.lower()
    # "show me a map of cases" is a NEW request, not a question about the last chart
    if re.match(r"^\s*(show|draw|plot|make|give|create)( me)?\b", q) and not re.search(r"\b(explain|mean|denote)", q):
        return False
    return bool(EXPLAIN_RE.search(q))


NEW = ("Every value is NEW {measure} in the time window. CovKG stores some countries as daily counts and "
       "others as running totals; the chatbot converts the running totals (value on the last day minus the "
       "value before the window), so countries can be compared fairly.")

# what the chart is, how to read it, and what to be careful about; {measure} is filled in
GUIDE = {
    "rank": ("a horizontal bar chart (a ranking)",
             "Each bar is one place; the longer the bar, the more {measure}, and the number at the end of the bar "
             "is the exact value. The top bar is rank 1. " + NEW,
             "These are raw counts, not rates: big countries rank high simply because more people live there."),
    "compare": ("a bar chart comparing places",
                "Each bar is one place, so you can compare their {measure} side by side. " + NEW,
                "Raw counts favour big places; and countries report differently (some only by state, some by county)."),
    "share": ("a share chart (donut)",
              "The whole circle is the total {measure} of the places shown; each slice is one place's part, labelled "
              "in percent. " + NEW,
              "A share only says how the total is split; a big share can simply mean a big population."),
    "breakdown": ("a bar chart split by a non-geographic dimension",
                  "Each bar is one group (for example a race, a disease or an air-quality band) and its length is the "
                  "{measure} counted in that group; when shown, the percent is the group's share of the total.",
                  "Where every day carries several bands (one per pollutant), a case is counted once per band it "
                  "carries, so the values then do not add up to a total."),
    "trend": ("a line chart over time",
              "The horizontal axis is time and the vertical axis is the {measure} in each period (day, month or year); "
              "each line is one place (see the legend). A rising line means growth; a peak is the worst period. " + NEW,
              "Data ends at different dates per country (the United States stops on 10 June 2021), and early US "
              "county data is garbled, so very high values in January-February 2020 are artefacts."),
    "profile": ("a profile of one place: its total and a line chart over time",
                "The headline numbers summarise the place over the window; the line shows the {measure} per month. " + NEW,
                "A place can appear smaller than it was if its data stops early or is reported only at a coarse level."),
}

NO_CHART = ("There is no chart yet to explain. Ask a question first, for example "
            "\"Top 10 German states by cases in 2021\", then ask \"what does this chart show?\".")


def explain(question: str, last) -> tuple[str, dict]:
    """Text-only explanation of the previous turn's chart. `last` is a memory.Turn or None."""
    prev = getattr(last, "answer", None) or {}
    if not prev.get("op") or prev["op"] not in GUIDE:
        return NO_CHART, {}
    kind, how, caveat = GUIDE[prev["op"]]
    measure = "deaths" if prev.get("measure") == "Deaths" else "cases"
    how = how.format(measure=measure)
    title = prev.get("chart_title") or ""
    text = (f"**What the chart shows.** It is {kind}" + (f": \"{title}\"" if title else "")
            + f", answering \"{last.question}\".\n\n**How to read it.** {how}\n\n"
            f"**What it tells us.** {prev.get('text', '').strip()}\n\n**Keep in mind.** {caveat}")
    facts = {"explaining_question": last.question, "chart_type": kind, "chart_title": title, "how_to_read": how,
             "caveat": caveat, "previous_answer": prev.get("text", ""), "previous_facts": prev.get("facts", {})}
    return text, facts
