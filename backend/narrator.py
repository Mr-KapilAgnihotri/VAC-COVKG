"""
NARRATION: writes the text that explains the chart.

Grounding rule: every number in the explanation is computed in Python first
(the `facts` dictionary). The LLM is only asked to put those facts into clear
prose; it is told never to introduce a number that is not in the facts.
This prevents "hallucinated" statistics, the classic failure of LLM analytics.

If the LLM is unavailable, a template sentence built from the same facts is
used, so the answer is always correct, just less eloquent.
"""
from __future__ import annotations

import json
import logging
import re

from backend import grounding
from backend.llm import get_llm

log = logging.getLogger(__name__)

SYSTEM = """You are a public-health data analyst explaining a chart to a non-expert.
Write 3 to 5 sentences of plain prose (no headings, no bullet points, no markdown tables).
Rules:
- Use ONLY the numbers present in FACTS. Never invent, estimate or recompute numbers.
- Quote numbers as they appear in FACTS (rounding decimals or writing "1.7 million" is fine;
  do not calculate new differences, ratios or percentages yourself). Keep units (e.g. "per 100,000 people").
- Start with the direct answer to the question, then the most interesting pattern,
  then one caveat from facts.caveats if there is one, worded faithfully. If facts.caveats is
  empty, say nothing about caveats.
- Do not claim totals, shares, rankings or "dominance" that are not stated in FACTS.
- Values are NEW cases or deaths within the time window (facts.window), not running totals.
- Do not explain causes; the data cannot show why numbers rose or fell."""


def _default(o):
    return str(o)


def ungrounded_numbers(text: str, facts: dict, extra: str = "") -> list[str]:
    """Data values in `text` that match no computed fact (see backend/grounding.py)."""
    return grounding.trace(text, grounding.facts_index(facts), extra)[1]


FILLER = re.compile(r"\s*[^.!?]*\b(no|without any)\s+(additional\s+|further\s+|other\s+)?caveats?\b[^.!?]*[.!?]", re.I)


def _drop_filler(text: str) -> str:
    """Remove sentences such as "No caveats are noted in the data." (the model adds them despite the prompt)."""
    return FILLER.sub("", text).strip()


def narrate(question: str, chart_desc: str, facts: dict, fallback: str) -> tuple[str, str]:
    """Returns (text, source) where source is 'llm' or 'template'."""
    llm = get_llm()
    empty = not (facts.get("items") or facts.get("series"))
    if llm.enabled and facts and not empty:          # nothing found: the plain template says so best
        user = (f"QUESTION: {question}\nCHART: {chart_desc}\n"
                f"FACTS: {json.dumps(facts, default=_default, ensure_ascii=False)}")
        text = llm.complete(SYSTEM, user, purpose="narrate")
        if text:
            text = _drop_filler(text)
            # "381 556" with a (narrow) no-break space as thousands separator -> "381,556"
            text = re.sub(r"(?<=\d)[    ](?=\d{3}(?!\d))", ",", text)
            text = grounding.tidy_numbers(text)
            bad = ungrounded_numbers(text, facts, question + " " + chart_desc)
            swapped = grounding.swapped_values(text, grounding.facts_index(facts))
            if not bad and not swapped:
                return text, "llm"
            log.warning("LLM narration not used: numbers not in the facts %s, attached to the wrong name %s", bad, swapped)
    return fallback, "template"
