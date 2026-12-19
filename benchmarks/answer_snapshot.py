"""
Record the chatbot's answers to a fixed question set, and compare two recordings.

    python -m benchmarks.answer_snapshot record data/answers_before.json
    python -m benchmarks.answer_snapshot diff data/answers_before.json data/answers_after.json

Used around data-integrity changes: every answer that changed, and by how much, is listed.
"""
from __future__ import annotations

import json
import os
import sys
import time

QUESTIONS = [
    # the paper's competency queries (Table 8)
    "Which district had the most confirmed cases on January 1, 2021 in Bangladesh and what is its population?",
    "What is the number of deaths among occupation Engineers in the United States in the year 2020 at hot temperature?",
    "What disease comorbidity has the highest number of deaths during month February of year 2020?",
    "What disease comorbidity has the highest number of deaths during month December of year 2020?",
    "How many confirmed cases are in urban areas compared to rural areas in the United States?",
    "Which countries have the strongest vaccine hesitancy for vaccines available after one year?",
    "How many deaths occurred in homelike environments in month January of year 2021?",
    "What kind of thermal weather has most number of confirmed and/or death on January 1, 2021 in Feni, Chittagong, Bangladesh?",
    "How many patients died of Covid-19 in Asia in region of hazardous air pollution in 2020?",
    "Which race has the most deaths in 2021?",
    "What is the total number of confirmed cases in medical professions?",
    # comorbidity (multi-valued records, overlapping conditions)
    "Deaths by comorbidity in the United States in 2021",
    "Deaths with diabetes in Texas in January 2021",
    "Monthly deaths with diabetes in the United States in 2021",
    "How many deaths had influenza and pneumonia in 2020?",
    # Slovakia (contaminated Kosice records) and running totals
    "Cases in Slovakia by region in 2020",
    "Monthly cases in Slovakia in 2020",
    "Cases in Kosice in September 2020",
    "Top 10 US states by cases in 2020",
    "Cases in Los Angeles County in March 2020",
    "Monthly cases in California in 2020",
    # the sidebar examples
    "Top 10 German states by cases in 2021",
    "Which countries had the most deaths in 2021?",
    "Monthly cases in India in 2021",
    "Share of cases by country in 2020",
    "Deaths in the United States by race",
    "What share of US deaths happened in nursing homes?",
    "PM2.5 bands in South Africa",
    "Cases among engineers in Slovakia on hot days",
    "Cases among professionals in Turkey on hot days",
]


def summarize(a) -> dict:
    d = a.to_dict() if hasattr(a, "to_dict") else a
    return {"text": d.get("text"), "facts": d.get("facts"), "table": d.get("table"),
            "caveats": d.get("caveats"), "seconds": d.get("seconds")}


def record(path: str) -> None:
    os.environ.setdefault("USE_LLM", "false")
    from backend.answer import Assistant
    from store import make_store
    bot = Assistant(make_store(timeout=900))           # one question over 15 minutes is recorded as a timeout
    out = {}
    for q in QUESTIONS:
        t = time.perf_counter()
        try:
            out[q] = summarize(bot.ask(q, None))
        except Exception as e:  # noqa: BLE001
            out[q] = {"error": repr(e)}
        print(f"{time.perf_counter() - t:6.1f} s  {q}", flush=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=str)


def _numbers(d) -> dict:
    """Flatten facts/table into {path: number}."""
    out = {}

    def walk(x, p):
        if isinstance(x, dict):
            key = x.get("name") or x.get("group") or x.get("period")
            for k, v in x.items():
                walk(v, f"{p}/{key}.{k}" if key and k not in ("name", "group", "period") else f"{p}.{k}")
        elif isinstance(x, list):
            for i, v in enumerate(x):
                walk(v, f"{p}[{i}]")
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            out[p] = float(x)
    walk({"facts": d.get("facts"), "table": d.get("table")}, "")
    return out


def diff(before: str, after: str) -> None:
    b = json.load(open(before, encoding="utf-8"))
    a = json.load(open(after, encoding="utf-8"))
    for q in QUESTIONS:
        if q not in b or q not in a:
            continue
        nb, na = _numbers(b[q]), _numbers(a[q])
        changed = [(k, nb.get(k), na.get(k)) for k in sorted(set(nb) | set(na))
                   if nb.get(k) != na.get(k) and "seconds" not in k]
        if changed or b[q].get("text") != a[q].get("text"):
            print(f"\n### {q}")
            print(f"before: {(b[q].get('text') or b[q].get('error') or '')[:400]}")
            print(f"after:  {(a[q].get('text') or a[q].get('error') or '')[:400]}")
            for k, x, y in changed[:12]:
                pct = f" ({(y - x) / x * 100:+.1f}%)" if x and y is not None else ""
                print(f"   {k}: {x} -> {y}{pct}")


if __name__ == "__main__":
    {"record": lambda: record(sys.argv[2]), "diff": lambda: diff(sys.argv[2], sys.argv[3])}[sys.argv[1]]()
