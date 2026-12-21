"""
Phase A harness: score the chatbot against the gold set (benchmarks/gold_set.py).

    python -m benchmarks.gold_eval plan  --llm off|record|replay        # parser only, seconds
    python -m benchmarks.gold_eval full  --llm off|record|replay [--timeout 300] [--fresh]
    python -m benchmarks.gold_eval report                               # docs/BASELINE_PHASE_A.md

plan  runs understand() on every question (threads in order, with conversation memory) and compares the
      plan with the expectation, field by field. No data store is opened.
full  runs Assistant.ask against the data store and also scores the outcome (answer / refusal), the
      chart kind, caveats and whether every number in the text is grounded in the computed facts.
      Results are saved after every question; a rerun resumes unless --fresh.

--llm record  calls the configured LLM and saves every reply to benchmarks/gold_llm_replies.json
--llm replay  answers every LLM call from that file (offline; a miss behaves like an LLM outage)
--llm off     rules and templates only

Numeric accuracy of the answers themselves is measured by the real-data oracles (pytest -m realdata);
gold items get oracle values as their plans become correct (phases D and E).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPLIES = ROOT / "benchmarks" / "gold_llm_replies.json"
RESULTS = {"plan": ROOT / "data" / "gold_plan.json", "full": ROOT / "data" / "gold_full.json"}
REPORT = ROOT / "docs" / "BASELINE_PHASE_A.md"

PLAN_FIELDS = ("op", "cuboids", "measure", "places", "members", "members_any", "start", "end", "grain",
               "group_by", "top_n", "per100k", "respondent_share")
HESITANCY_LEVELS = ("hesitancyScore", "vaccineAvailabilityTimeRange")


def expectations(item: dict) -> dict:
    """The fields an answer is scored on, with the suite-wide rules added (phase D, owner 21 Dec 2026):
      * places: an answer may use only the places the gold lists; none listed = none (no invented places);
      * respondent_share: a vaccine-hesitancy answer is a share of survey respondents unless the item
        asks for counts ("counts": True)."""
    e = dict(item["expect"])
    if e["outcome"] in ("answer", "text"):
        e.setdefault("places", [])
        if "vaccinehesitancy" in (e.get("cuboids") or []) and e.get("op") != "correlate":
            e.setdefault("respondent_share", not e.get("counts", False))
    return e


# ============================================================================ LLM record / replay
class Replay:
    """Wrap LLM.complete: record every reply, or answer from the recording (offline)."""

    def __init__(self, mode: str, path: Path = REPLIES):
        self.mode, self.path = mode, path
        self.replies = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.misses = 0
        self.dirty = False

    @staticmethod
    def key(purpose: str, json_mode: bool, system: str, user: str, schema: dict | None = None) -> str:
        from backend.llm import schema_tag, variant_tag
        tag = schema_tag(schema) + variant_tag(purpose)
        return hashlib.sha256(f"{purpose}|{json_mode}{tag}|{system}|{user}".encode()).hexdigest()[:24]

    def install(self) -> None:
        if self.mode == "off":
            os.environ["USE_LLM"] = "false"
            return
        from backend import llm as L
        if self.mode == "replay":
            os.environ["USE_LLM"] = "true"
            os.environ.setdefault(L.config.LLM_KEY_VAR, "replay")      # enabled without a real key
        real = L.LLM.complete
        rp = self

        def complete(self_, system, user, purpose="narrate", json_mode=False, max_tokens=None, valid=None, schema=None):
            k = rp.key(purpose, json_mode, system, user, schema)
            if rp.mode == "replay":
                if k not in rp.replies:
                    rp.misses += 1
                return rp.replies.get(k)
            text = real(self_, system, user, purpose=purpose, json_mode=json_mode, max_tokens=max_tokens, valid=valid,
                        schema=schema)
            if text is not None:
                rp.replies[k] = text
                rp.dirty = True
            return text

        L.LLM.complete = complete
        if self.mode == "replay":
            L.LLM.enabled = property(lambda self_: True)

    def save(self) -> None:
        if self.dirty:
            self.path.write_text(json.dumps(self.replies, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            self.dirty = False


# ============================================================================ what the system planned
def _flag(slots: dict, *names) -> bool:
    return any(bool(slots.get(n)) for n in names)


def canonical(u) -> dict:
    """The comparable parts of an Understanding."""
    s = u.slots or {}
    plans = u.plans or []
    p0 = plans[0] if plans else None
    cuboids = sorted({p.cuboid for p in plans} | {x["cuboid"] for p in plans for x in (p.across or [])}
                     | {x["cuboid"] for x in (s.get("across") or [])})
    members = [m["name"] for m in s.get("members") or []] + list(s.get("highlight") or [])   # "share of X": X
    members += [v for p in plans for x in (p.across or []) for v in x.get("values", [])]
    members += [v for p in plans for lv, vals in (p.filters or {}).items()
                if lv not in ("country", "adm1", "adm2", "continent") for v in vals]
    if u.op == "help":
        outcome = "catalog"
    elif u.op == "explain":
        outcome = "explain"
    elif u.clarification:
        outcome = "refuse"
    elif _flag(s, "output_text", "no_chart") or s.get("output") == "text":
        outcome = "text"
    elif s.get("why") or u.op == "why":
        outcome = "why"
    elif u.op == "catalog":
        outcome = "catalog"
    else:
        outcome = "answer"
    return {
        "outcome": outcome, "op": u.op, "cuboids": cuboids,
        "measure": p0.measure if p0 else s.get("measure"),
        "places": sorted({x["name"] for x in s.get("places") or []}),
        "members": sorted(set(members)),
        "start": (p0.time.start if p0 else None) or s.get("start"),
        "end": (p0.time.end if p0 else None) or s.get("end"),
        "grain": (p0.time.grain if p0 else None) or s.get("grain"),
        "group_by": (p0.group_by or p0.series_by) if p0 else (s.get("group_by") or s.get("series_by")),
        "top_n": p0.top_n if p0 else s.get("top_n"),
        "per100k": _flag(s, "per100k", "per_capita", "rate", "normalize"),
        "respondent_share": bool(s.get("ratio")) or (u.op == "share" and
                                                     ((p0.group_by if p0 else s.get("group_by")) in HESITANCY_LEVELS)),
        "nlu_source": u.nlu_source, "followup": u.followup, "clarification": u.clarification,
    }


def _low(x) -> str:
    return re.sub(r"\s+", " ", str(x)).strip().lower()


def field_ok(name: str, want, got: dict) -> bool:
    if name == "members":
        have = {_low(m) for m in got["members"]}
        return all(_low(w) in have for w in want)
    if name == "members_any":
        have = {_low(m) for m in got["members"]}
        return any(_low(w) in have for w in want)
    g = got.get(name)
    if name in ("cuboids", "places"):
        return {_low(x) for x in g or []} >= {_low(x) for x in want} if name == "cuboids" else \
            {_low(x) for x in g or []} == {_low(x) for x in want}
    if name in ("per100k", "respondent_share"):
        return bool(g) == bool(want)
    if isinstance(want, list):
        return g in want
    return g == want


def score_plan(item: dict, got: dict) -> dict:
    e = expectations(item)
    fields = {f: field_ok(f, e[f], got) for f in PLAN_FIELDS if f in e}
    want_out = e["outcome"]
    out_ok = got["outcome"] == want_out
    return {"outcome_ok": out_ok, "fields": fields,
            "plan_ok": out_ok and all(fields.values()) if want_out in ("answer", "text") else out_ok}


# ============================================================================ what the system answered
REFUSAL_RE = re.compile(r"cannot|can't|can not|no data|not recorded|holds no|has no|does not (cover|hold|record|say)|"
                        r"not available|is not in|isn't in|not applied|no country|outside|only (covers|holds)|there is no|no \w+ data", re.I)
OUTSIDE_CAUSES_RE = re.compile(r"holiday|thanksgiving|christmas|new year'?s? (gathering|celebration)|variant|alpha|"
                               r"gathering|travel|vaccine rollout|lockdown|winter weather|indoors|fatigue", re.I)
NO_CAUSE_RE = re.compile(r"(does not|doesn't|cannot|can't|do not|don't) (record|say|tell|explain|contain|hold|show) "
                         r"(why|cause|reason)|causes? (are|is) not (in|recorded)|not (record|contain) (the )?causes?", re.I)
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}(?:st|nd|rd|th)?,? \d{4}\b|"
                     r"\b\d{1,2} (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d{4}\b", re.I)
NUM_RE = re.compile(r"(?<![\w.#])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(%|percent|million|thousand|k\b|m\b)?", re.I)
SCALE = {"million": 1e6, "m": 1e6, "thousand": 1e3, "k": 1e3}


def numbers_in_text(text: str) -> list[tuple[float, float, str]]:
    """(value, tolerance, as written) for every number in the text, dates and years left out."""
    t = DATE_RE.sub(" ", text or "")
    t = re.sub(r"(?i)\b(covid|sars-cov)-\d+\b", " ", t)            # names, not numbers ("COVID-19")
    t = re.sub(r"\(?https?://\S+", " ", t)
    out = []
    for m in NUM_RE.finditer(t):
        whole, frac, unit = m.group(1), m.group(2) or "", (m.group(3) or "").lower()
        v = float(whole.replace(",", "") + frac)
        if not frac and not unit and 2019 <= v <= 2023:
            continue                                   # a year
        scale = SCALE.get(unit, 1.0)
        tol = 0.5 * 10 ** (-len(frac) + 1) * scale if frac else 0.5 * scale
        out.append((v * scale, max(tol, abs(v * scale) * 0.0005), m.group(0).strip()))
    return out


def grounded(text: str, facts, question: str = "") -> tuple[int, list[str]]:
    from benchmarks.answer_snapshot import _numbers
    pool = list(_numbers(facts).values())
    pool += [v for v, _, _ in numbers_in_text(question)]           # numbers the user said ("per 100,000")

    def strings(x):                                   # code-written caveat sentences inside the facts
        if isinstance(x, str):
            yield x
        elif isinstance(x, dict):
            for v in x.values():
                yield from strings(v)
        elif isinstance(x, list):
            for v in x:
                yield from strings(v)
    pool += [v for t in strings(facts) for v, _, _ in numbers_in_text(t)]
    bad, n = [], 0
    for v, tol, raw in numbers_in_text(text):
        if (v <= 12 and float(v).is_integer()) or raw in ("100%", "100 percent"):
            continue                                   # structural counts ("top 10"), "more than 100%"
        n += 1
        if not any(abs(v - p) <= tol * 1.001 or abs(v - p * 100) <= tol * 1.001 for p in pool):
            bad.append(raw)
    return n, bad


def score_full(item: dict, a: dict) -> dict:
    e = item["expect"]
    text = a.get("text") or ""
    refused = bool(a.get("clarification")) or (not a.get("table") and bool(REFUSAL_RE.search(text)))
    partial = not refused and text.startswith("**Not applied:**")     # answered, without one condition
    if a.get("error"):
        outcome = "error"
    elif a.get("timeout"):
        outcome = "timeout"
    elif a.get("op") == "help":
        outcome = "catalog"
    elif refused:
        outcome = "refuse"
    elif partial:
        outcome = "partial"
    else:
        outcome = "answer"
    want = e["outcome"]
    if want == "refuse":
        ok = outcome in ("refuse", "partial") and any(w.lower() in text.lower() for w in e.get("reason", [""]))
    elif want == "text":
        ok = outcome == "answer" and a.get("chart_kind") in (None, "none")
    elif want == "catalog":
        words = sum(w in text.lower() for w in ("air pollution", "weather", "cases", "deaths", "occupation"))
        ok = outcome in ("answer", "catalog") and words >= 2 and bool(re.search(r"20(20|21|22)", text))
    elif want == "why":
        ok = outcome != "error" and not OUTSIDE_CAUSES_RE.search(text) and bool(NO_CAUSE_RE.search(text))
    else:
        ok = outcome in ("answer", "partial")
    status = (a.get("facts") or {}).get("status")
    status_ok = None
    if "status" in e:                                  # e.g. data_quarantined: set-aside data, never "no records"
        status_ok = status == e["status"]
        ok = ok and status_ok
    if status == "data_quarantined" and re.search(r"\bno \w+ (were|was) recorded", text, re.I):
        ok = False                                     # excluded corrupt data reported as a real zero
    chart_ok = None
    if "chart" in e and outcome in ("answer", "partial", "catalog"):
        chart_ok = (a.get("chart_kind") or "none") in e["chart"]
    caveat_ok = None
    if "caveat" in e and outcome in ("answer", "partial"):
        blob = " ".join([text] + list(a.get("caveats") or []) + list(a.get("notes") or [])).lower()
        caveat_ok = any(w.lower() in blob for w in e["caveat"])
    n, bad = grounded(text, {"facts": a.get("facts"), "table": a.get("table")}, item.get("q", "")) if outcome in ("answer", "partial") else (0, [])
    return {"outcome": outcome, "outcome_ok": ok, "chart_ok": chart_ok, "caveat_ok": caveat_ok,
            "status": status, "status_ok": status_ok, "numbers": n, "ungrounded": bad}


# ============================================================================ runners
def _threads(items: list[dict]) -> list[list[dict]]:
    out, by = [], {}
    for x in items:
        if x.get("thread"):
            if x["thread"] not in by:
                by[x["thread"]] = []
                out.append(by[x["thread"]])
            by[x["thread"]].append(x)
        else:
            out.append([x])
    return out


def _usage() -> dict:
    """Calls, replies per provider and tokens of this run (names and counts only)."""
    from backend.llm import get_llm
    st = get_llm().status()
    out = {"calls": st["calls"], "cache_hits": st["cache_hits"], "tokens": st["tokens"],
           "replies": {p: v["replies"] for p, v in st["providers"].items()}}
    log = [c for c in get_llm().call_log if c.get("purpose") == "parse"]
    if log:
        import statistics
        med = lambda k: statistics.median(c.get(k, 0) for c in log)          # noqa: E731
        out["parse_latency"] = {"calls": len(log), "median_ms": med("ms"), "median_output_tokens": med("output"),
                                "median_input_tokens": med("input"), "median_cache_read": med("cache_read"),
                                "cache_hit_calls": sum(1 for c in log if c.get("cache_read")),
                                "ms_per_output_token": round(sum(c["ms"] for c in log) /
                                                             max(1, sum(c.get("output", 0) for c in log)), 2)}
    return out


# ---------------------------------------------------------------- tuning / held-out split (phase D)
# About 30% of the gold set is HELD OUT: prompt tuning looks only at the tuning split, and the held-out
# split is scored once at the end, so the reported accuracy is not the accuracy of a prompt fitted to it.
# Whole conversations and whole competency families (all 5 wordings of CQn) fall on one side, so no
# wording of a held-out question is seen while tuning.
HOLDOUT_TENTHS = 3


def split_key(item: dict) -> str:
    if item.get("thread"):
        return "thread:" + item["thread"]
    return item["id"].split(".")[0]                       # CQ7.3 -> CQ7


def split_of(item: dict) -> str:
    h = int(hashlib.sha256(("covkg-gold-split|" + split_key(item)).encode()).hexdigest(), 16)
    return "holdout" if h % 10 < HOLDOUT_TENTHS else "tune"


def summary(res: dict, failures: bool = True) -> str:
    """Plan accuracy per split and group; failures are listed for the TUNING split only."""
    from benchmarks.gold_set import SCORED
    out = []
    for sp in ("tune", "holdout"):
        items = [x for x in SCORED if split_of(x) == sp and "score" in res.get(x["id"], {})]
        ok = sum(res[x["id"]]["score"]["plan_ok"] for x in items)
        by = {}
        for x in items:
            g = by.setdefault(x["group"], [0, 0])
            g[0] += res[x["id"]]["score"]["plan_ok"]
            g[1] += 1
        out.append(f"{sp}: {ok}/{len(items)} plan right  " + "  ".join(f"{g} {a}/{b}" for g, (a, b) in sorted(by.items())))
    if failures:
        for x in SCORED:
            r = res.get(x["id"], {})
            if split_of(x) != "tune" or "score" not in r or r["score"]["plan_ok"]:
                continue
            bad = [f for f, v in r["score"]["fields"].items() if not v]
            got = r["got"]
            out.append(f"  {x['id']:7} want {x['expect'].get('outcome')}/{x['expect'].get('op')} got "
                       f"{got.get('outcome')}/{got.get('op')} bad {bad}  {x['q'][:70]}")
            if got.get("clarification"):
                out.append(f"          refusal: {got['clarification'][:150]}")
    return "\n".join(out)


def run_plan(llm_mode: str, split: str = "all") -> dict:
    rp = Replay(llm_mode)
    rp.install()
    from backend.catalog import get_catalog
    from backend.entities import EntityLinker
    from backend.memory import ConversationStore, Turn
    from backend.nlu import understand
    from benchmarks.gold_set import ALL
    cat = get_catalog()
    linker = EntityLinker(cat)
    results = {}
    for thread in _threads(ALL):
        if split != "all" and split_of(thread[0]) != split:
            continue
        mem, sid = ConversationStore(), "gold"
        for item in thread:
            last = mem.last(sid) if item.get("thread") else None
            t = time.perf_counter()
            try:
                u = understand(item["q"], linker, cat, last)
                got = canonical(u)
                if not u.clarification and u.op not in ("help", "explain"):
                    mem.add(sid, Turn(question=item["q"], slots=u.slots, answer={"op": u.op}))
            except Exception as exc:  # noqa: BLE001
                got = {"outcome": "error", "error": repr(exc)}
            rec = {"got": got, "seconds": round(time.perf_counter() - t, 3)}
            if item["group"] != "seed":
                rec["score"] = score_plan(item, got) if got.get("outcome") != "error" else \
                    {"outcome_ok": False, "fields": {}, "plan_ok": False}
            results[item["id"]] = rec
            rp.save()
    results["_meta"] = {"llm": llm_mode, "split": split, "replay_misses": rp.misses, "at": time.strftime("%Y-%m-%d %H:%M"),
                        "llm_usage": _usage()}
    RESULTS["plan"].write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return results


def _summary(a) -> dict:
    d = a.to_dict()
    keep = ("op", "text", "clarification", "chart_kind", "caveats", "notes", "facts", "nlu_source",
            "narration_source", "seconds", "followup")
    out = {k: d.get(k) for k in keep}
    out["table"] = (d.get("table") or [])[:60]
    out["plans"] = d.get("plans")
    return out


def run_full(llm_mode: str, timeout: float, fresh: bool) -> dict:
    rp = Replay(llm_mode)
    rp.install()
    from backend.answer import Assistant
    from benchmarks.gold_set import ALL
    from store import make_store
    path = RESULTS["full"]
    results = {} if fresh or not path.exists() else json.loads(path.read_text(encoding="utf-8"))
    bot = Assistant(make_store(timeout=timeout))
    for thread in _threads(ALL):
        if all(x["id"] in results for x in thread):
            continue
        sid = f"gold-{thread[0]['id']}" if thread[0].get("thread") else None
        for item in thread:
            t = time.perf_counter()
            try:
                a = _summary(bot.ask(item["q"], sid))
            except Exception as exc:  # noqa: BLE001
                msg = repr(exc)
                a = {"error": msg, "timeout": "timeout" in msg.lower() or "timed out" in msg.lower()}
            a["wall"] = round(time.perf_counter() - t, 1)
            if item["group"] != "seed":
                a["score"] = score_full(item, a)
            results[item["id"]] = a
            print(f"{a['wall']:7.1f} s  {item['id']:7} {a.get('score', {}).get('outcome', 'seed'):8} "
                  f"{'ok ' if a.get('score', {}).get('outcome_ok') else '-- '} {item['q'][:70]}", flush=True)
            path.write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
            rp.save()
    results["_meta"] = {"llm": llm_mode, "timeout": timeout, "replay_misses": rp.misses,
                        "at": time.strftime("%Y-%m-%d %H:%M"), "llm_usage": _usage()}
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return results


# ============================================================================ report
HAND_REVIEW = [
    "O24, O25 and O14 lose the conversation or the question completely: the answer is about cases in Germany or "
    "California over 2020-2022, not what was asked. This is the most serious failure seen.",
    "O28's refusal is honest, but its reason is vague (\"the weather data has no record for the regions and days\"). "
    "The real reason is that US weather has no temperature at all, so it should say so and offer what can be answered.",
    "CQ2 (US engineers on hot days) is accepted as a refusal because the answer leads with \"Not applied: "
    "temperature\" and then gives the yearly total. Phase E should make the reason \"US weather has no temperature\".",
    "Narration is Claude Haiku 5.5 (70 answers; template text where facts were empty or the narrator's own check "
    "rejected a number). Its numbers are grounded, but it sometimes prints raw floats (\"8289.0\") and it often "
    "says plainly when the chart does not answer the question (\"the chart does not show a metropolitan versus "
    "nonmetropolitan comparison\"). That exposes a wrong plan honestly, but it is not an answer.",
    "O39 fails automatically, though its text is a correct refusal (\"the 21 counts cannot be added together\"): "
    "it still shows a table, and the strict rule needs a refusal without data. O38 shows why the rule stays strict: "
    "it says it cannot compare, then reports all 19,228,573 US cases as cases \"among registered nurses\".",
]


def fully_correct(item: dict, plan_rec: dict, ans: dict) -> bool:
    fs = ans.get("score") or {}
    if not fs.get("outcome_ok"):
        return False
    if item["expect"]["outcome"] not in ("answer", "text"):
        return True
    return bool((plan_rec.get("score") or {}).get("plan_ok")) and fs.get("chart_ok") is not False \
        and fs.get("caveat_ok") is not False and not fs.get("ungrounded")


def _pct(k: int, n: int) -> str:
    return f"{k}/{n} ({k / n * 100:.0f}%)" if n else "n/a"


def report(plan_paths: dict[str, Path] | None = None) -> str:
    from benchmarks.gold_set import SCORED
    groups = ["paraphrase", "multiturn", "cross", "trap", "competency"]
    lines = ["# Phase A baseline: today's chatbot against the gold set", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `python -m benchmarks.gold_eval report`. "
             "Gold set: `benchmarks/gold_set.py` (owner's 40 + 13 competency questions x 5 wordings).", ""]
    plan_paths = plan_paths or {"rules": ROOT / "data" / "gold_plan_rules.json", "llm": ROOT / "data" / "gold_plan_llm.json"}
    plans = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in plan_paths.items() if p.exists()}
    lines += ["## 1. Plan accuracy (parser only)", "",
              "A plan is right when the outcome and every specified field match. Refusal items count here only for "
              "the outcome (the parser cannot refuse at query time; section 2 scores real refusals).", "",
              "| Group | " + " | ".join(f"plan right ({k})" for k in plans) + " |",
              "|---|" + "---|" * len(plans)]
    for g in groups + ["all"]:
        items = [x for x in SCORED if g == "all" or x["group"] == g]
        cells = []
        for k, res in plans.items():
            ok = sum(res.get(x["id"], {}).get("score", {}).get("plan_ok", False) for x in items)
            cells.append(_pct(ok, len(items)))
        lines.append(f"| {g} | " + " | ".join(cells) + " |")
    if plans:
        k0 = "llm" if "llm" in plans else next(iter(plans))
        res = plans[k0]
        lines += ["", f"Field accuracy ({k0}), over items that specify the field:", "",
                  "| Field | right |", "|---|---|"]
        for f in ("outcome",) + PLAN_FIELDS:
            vals = []
            for x in SCORED:
                sc = res.get(x["id"], {}).get("score")
                if not sc:
                    continue
                if f == "outcome":
                    vals.append(sc["outcome_ok"])
                elif f in sc["fields"]:
                    vals.append(sc["fields"][f])
            if vals:
                lines.append(f"| {f} | {_pct(sum(vals), len(vals))} |")
    full_p = RESULTS["full"]
    if full_p.exists():
        full = json.loads(full_p.read_text(encoding="utf-8"))
        meta = full.get("_meta", {})
        done = [x for x in SCORED if x["id"] in full]
        for x in done:                                   # rescored from the saved answers: scorer fixes apply
            full[x["id"]]["score"] = score_full(x, full[x["id"]])
        lines += ["", "## 2. End-to-end answers (data store)", "",
                  f"LLM: {meta.get('llm', '?')}; query timeout {meta.get('timeout', '?')} s; {len(done)}/{len(SCORED)} "
                  "questions run.", "",
                  "| Group | outcome right | chart appropriate | caveat present | numbers grounded | timeouts / errors |",
                  "|---|---|---|---|---|---|"]
        for g in groups + ["all"]:
            items = [x for x in done if g == "all" or x["group"] == g]
            sc = [full[x["id"]]["score"] for x in items]
            ch = [s["chart_ok"] for s in sc if s["chart_ok"] is not None]
            cv = [s["caveat_ok"] for s in sc if s["caveat_ok"] is not None]
            nums = sum(s["numbers"] for s in sc)
            bad = sum(len(s["ungrounded"]) for s in sc)
            te = sum(s["outcome"] in ("timeout", "error") for s in sc)
            lines.append(f"| {g} | {_pct(sum(s['outcome_ok'] for s in sc), len(sc))} | {_pct(sum(ch), len(ch))} | "
                         f"{_pct(sum(cv), len(cv))} | {_pct(nums - bad, nums)} | {te} |")
        refuse = [x for x in done if x["expect"]["outcome"] == "refuse"]
        answer = [x for x in done if x["expect"]["outcome"] == "answer"]
        lines += ["", f"- **Hard traps refused with the right reason:** "
                      f"{_pct(sum(full[x['id']]['score']['outcome_ok'] for x in refuse), len(refuse))}",
                  f"- **Answerable questions wrongly refused:** "
                  f"{_pct(sum(full[x['id']]['score']['outcome'] == 'refuse' for x in answer), len(answer))}"]
        walls = sorted(full[x["id"]].get("wall", 0) for x in done)
        if walls:
            lines.append(f"- **Latency:** median {statistics.median(walls):.1f} s, 90th percentile "
                         f"{walls[int(len(walls) * 0.9) - 1]:.1f} s, slowest {walls[-1]:.1f} s")
    if plans and full_p.exists():
        k0 = "llm" if "llm" in plans else next(iter(plans))
        lines += ["", "## 2b. Fully correct (plan right AND answer right)", "",
                  "Answerable: right plan, answered, right chart kind, warning present when required, every number "
                  "grounded. Refusals / catalog / why: judged on the answer alone.", "",
                  "| Group | fully correct |", "|---|---|"]
        for g in groups + ["all"]:
            items = [x for x in done if g == "all" or x["group"] == g]
            ok = sum(fully_correct(x, plans[k0].get(x["id"], {}), full[x["id"]]) for x in items)
            lines.append(f"| {g} | {_pct(ok, len(items))} |")
    lines += ["", "## 3. Release bar (docs/DESIGN_V2.md §9) vs baseline", "",
              "| Metric | Bar | Baseline |", "|---|---|---|"]
    if plans:
        k0 = "llm" if "llm" in plans else next(iter(plans))
        pm = [x for x in SCORED if x["group"] in ("paraphrase", "multiturn", "competency")
              and x["expect"]["outcome"] in ("answer", "text")]
        lines.append(f"| Plan accuracy (paraphrases + multi-turn, {k0}) | >= 95% | "
                     f"{_pct(sum(plans[k0].get(x['id'], {}).get('score', {}).get('plan_ok', False) for x in pm), len(pm))} |")
    if full_p.exists():
        sc = [full[x["id"]]["score"] for x in done]
        ch = [s["chart_ok"] for s in sc if s["chart_ok"] is not None]
        nums = sum(s["numbers"] for s in sc)
        bad = sum(len(s["ungrounded"]) for s in sc)
        lines += [f"| Appropriate chart | >= 95% | {_pct(sum(ch), len(ch))} |",
                  f"| Grounded narrative numbers | 100% | {_pct(nums - bad, nums)} |",
                  f"| Hard traps refused | 100% | {_pct(sum(full[x['id']]['score']['outcome_ok'] for x in refuse), len(refuse))} |"]
    lines.append("| Numbers correct when the plan is right | 100% | real-data oracles: `pytest -m realdata` (21/21 at phase 0) |")
    lines += ["", "## 3b. Hand review (things the automatic scores cannot see)", ""] + [f"- {h}" for h in HAND_REVIEW]
    # per-item detail
    lines += ["", "## 4. Per question", "",
              "| id | question | correct | plan | wrong fields | answer | notes |", "|---|---|---|---|---|---|---|"]
    k0 = ("llm" if "llm" in plans else next(iter(plans))) if plans else None
    if not full_p.exists():
        full = {}
    for x in SCORED:
        ps = plans[k0].get(x["id"], {}).get("score") if k0 else None
        wrong = [f for f, ok in (ps or {}).get("fields", {}).items() if not ok]
        if ps and not ps["outcome_ok"]:
            wrong.insert(0, "outcome=" + str(plans[k0][x["id"]]["got"].get("outcome")))
        fs = full.get(x["id"], {}).get("score")
        ans = "" if not fs else ("ok" if fs["outcome_ok"] else "x") + f" {fs['outcome']}" + \
            (" chart x" if fs["chart_ok"] is False else "") + (" caveat x" if fs["caveat_ok"] is False else "") + \
            (f" ungrounded {','.join(fs['ungrounded'][:3])}" if fs["ungrounded"] else "")
        q = x["q"].replace("|", "/")
        verdict = "yes" if fs and k0 and fully_correct(x, plans[k0].get(x["id"], {}), full[x["id"]]) else "no"
        lines.append(f"| {x['id']} | {q[:80]} | {verdict} | {'ok' if ps and ps['plan_ok'] else 'x' if ps else ''} | "
                     f"{', '.join(wrong)} | {ans} | {x.get('note', '')[:90]} |")
    text = "\n".join(lines) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "full", "report", "summary"])
    ap.add_argument("--split", choices=["tune", "holdout", "all"], default="all",
                    help="plan mode: which split to run (tune while tuning prompts; holdout once at the end)")
    ap.add_argument("--llm", choices=["off", "record", "replay"], default="off")
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--out", help="plan results path (default data/gold_plan_<rules|llm>.json)")
    a = ap.parse_args()
    if a.cmd == "plan":
        RESULTS["plan"] = Path(a.out) if a.out else ROOT / "data" / f"gold_plan_{'rules' if a.llm == 'off' else 'llm'}.json"
        res = run_plan(a.llm, a.split)
        sc = [v["score"] for k, v in res.items() if not k.startswith("_") and "score" in v]
        print(f"plan right: {sum(s['plan_ok'] for s in sc)}/{len(sc)}  (replay misses {res['_meta']['replay_misses']}) "
              f"LLM {res['_meta']['llm_usage']}")
        print(summary(res, failures=a.split == "tune"))
    elif a.cmd == "summary":
        path = Path(a.out) if a.out else ROOT / "data" / "gold_plan_llm.json"
        print(summary(json.loads(path.read_text(encoding="utf-8")), failures=False))
    elif a.cmd == "full":
        run_full(a.llm, a.timeout, a.fresh)
    else:
        print(report())


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main()
