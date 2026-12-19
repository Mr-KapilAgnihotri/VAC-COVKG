"""
FOLLOW-UP RESOLUTION: turning a short follow-up into a complete question (adapted from the prototype).

Theory: dialogue-state tracking with slot carry-over. The dialogue state is the previous turn's SLOTS
(op, cuboid, measure, group_by, series_by, places, members, start, end, grain, order, top_n). A
follow-up usually states only what CHANGES; everything it leaves out is inherited:

    turn 1  "Top 10 German states by cases in 2021"     -> rank, adm1, Germany, 2021
    turn 2  "And in 2022?"                              -> states only the window
            resolved:                                      rank, adm1, Germany, 2022

Kinds of follow-up (linguistic names in brackets):
  * leaving words out     "and in 2022?", "monthly", "top 5", "deaths?"       (ellipsis)
  * pointing back         "their trend", "show them over time"                (anaphora)
  * swapping a place      "what about Italy?", "Italy instead"                (substitution)
  * adding a place        "also add Austria"                                  (extension)
Two rules: a slot the new question STATES wins; a slot it does not state is copied.
Deterministic; the resolved slots still go through nlu.finalize() and query_builder.validate().
"""
from __future__ import annotations

import copy
import re

LINK = re.compile(r"^\s*(and|also|plus|but|so|now|then|ok(ay)?|what about|how about|same|instead|only|just)\b")
POINT_PLURAL = re.compile(r"\b(their|them|they|those|these|the ones|the same places|these places|those places)\b")
POINT_SINGLE = re.compile(r"\b(its|it|that place|this place|that one|this one)\b")
ADD = re.compile(r"\b(also|add|plus|too|as well|together with)\b")
SLOT_KEYS = {"op": ["op"], "cuboid": ["cuboid"], "measure": ["measure"], "group_by": ["group_by"],
             "grain": ["grain"], "order": ["order"], "top_n": ["top_n"], "time": ["start", "end"],
             "members": ["members"]}
FRIENDLY = {"rank": "ranking", "trend": "trend over time", "compare": "comparison", "share": "share of the total",
            "breakdown": "breakdown", "profile": "overview"}
MAX_LINES = 8


def _words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def is_followup(question: str, u, last) -> bool:
    if last is None or last.slots.get("op") in (None, "explain", "help"):
        return False
    q = question.lower().strip()
    explicit = set(u.explicit)
    if last.slots.get("ambiguous") and u.slots.get("places"):
        return True                       # the answer to "Which Logan County do you mean?"
    if LINK.search(q):
        return True
    if (POINT_PLURAL.search(q) or POINT_SINGLE.search(q)) and not {"op", "places"} <= explicit:
        return True
    if "op" not in explicit and explicit and _words(q) <= 8:
        return True                       # "Italy?", "in 2022", "monthly", "deaths"
    if "op" in explicit and "places" not in explicit and last.slots.get("places") and _words(q) <= 5:
        return True                       # "show the trend", "share?"
    return False


def _names(places: list) -> str:
    n = [p["name"] for p in places]
    return ", ".join(n[:3]) + (f" and {len(n) - 3} more" if len(n) > 3 else "")


def resolve(u, last, question: str) -> tuple[dict, str]:
    """Merge the new (partial) slots with the previous turn. Returns (slots, note)."""
    q = question.lower()
    prev = copy.deepcopy(last.slots)
    new = u.slots
    explicit = set(u.explicit)
    base = copy.deepcopy(prev)
    base["ambiguous"] = new.get("ambiguous", [])
    changed, kept = [], []
    if prev.get("ambiguous") and new.get("places"):
        # the user answered a clarifying question: the chosen place fills the ambiguous slot
        base["places"] = prev.get("places", []) + new["places"]
        base["ambiguous"] = new.get("ambiguous", [])
        for slot, keys in SLOT_KEYS.items():
            if slot in explicit and slot != "op":
                for k in keys:
                    base[k] = new.get(k)
        return base, f'Answer to the question about "{prev["ambiguous"][0]["text"].title()}": {_names(new["places"])}'

    for slot, keys in SLOT_KEYS.items():                 # 1) every stated slot wins
        if slot in explicit:
            for k in keys:
                base[k] = new.get(k)
    if "group_by" in explicit:
        base["series_by"] = None
    if base.get("cuboid") != prev.get("cuboid"):
        # a new cuboid has other dimensions: what belonged to the old one is not inherited
        geo = ("continent", "country", "adm1", "adm2")
        if "group_by" not in explicit and base.get("group_by") not in geo:
            base["group_by"] = new.get("group_by")
            if base["op"] == "breakdown" and not base["group_by"]:
                base["op"] = new.get("op") or "rank"
        if "members" not in explicit:
            base["members"] = []
        if "measure" not in explicit:
            base["measure"] = None                        # re-chosen from what the new cuboid holds
        if "op" not in explicit and new.get("op") == "breakdown":
            base["op"], base["group_by"] = "breakdown", new.get("group_by")
    if base["op"] != prev.get("op"):
        changed.append(FRIENDLY.get(base["op"], base["op"]))
    if "measure" in explicit and new.get("measure") != prev.get("measure"):
        changed.append("deaths" if new["measure"] == "Deaths" else "cases")
    if "time" in explicit and (new.get("start"), new.get("end")) != (prev.get("start"), prev.get("end")):
        changed.append(f"{new.get('start')} to {new.get('end')}")
    for slot, word in (("top_n", "top {}"), ("grain", "by {}"), ("group_by", "by {}")):
        if slot in explicit and new.get(slot) != prev.get(slot):
            changed.append(word.format(new.get(slot)))
    if "cuboid" in explicit and new.get("cuboid") != prev.get("cuboid"):
        changed.append(f"{new['cuboid']} data")

    # 2) places: replace, add, or point back to the previous answer
    if "places" in explicit:
        if ADD.search(q):
            seen = {p["iri"] for p in prev.get("places", [])}
            base["places"] = prev.get("places", []) + [p for p in new["places"] if p["iri"] not in seen]
            changed.append("added " + _names(new["places"]))
            if base["op"] in ("rank", "profile") and len(base["places"]) >= 2 and "op" not in explicit:
                base["op"] = "compare"
        else:
            base["places"] = new["places"]
            if [p["iri"] for p in new["places"]] != [p["iri"] for p in prev.get("places", [])]:
                changed.append(_names(new["places"]))
    elif POINT_PLURAL.search(q) and last.result_members:
        base["places"] = list(last.result_members)
        changed.append(f"the {len(base['places'])} places from the previous answer")
        if "op" not in explicit and prev.get("op") in ("rank", "share") and "trend" not in q:
            base["op"] = "compare"
    elif POINT_SINGLE.search(q) and last.result_members and not prev.get("places"):
        base["places"] = list(last.result_members[:1])
        changed.append(base["places"][0]["name"])

    # a remembered top-N ranking makes no sense as a single trend line per place beyond MAX_LINES
    if base["op"] == "trend" and len(base.get("places", [])) > MAX_LINES:
        base["places"] = base["places"][:MAX_LINES]
        changed.append(f"first {MAX_LINES} places (one line each)")
    if base["op"] == "trend" and "grain" not in explicit:
        base["grain"] = None                              # re-derived from the window
    if "time" not in explicit and base.get("start"):
        kept.append(f"{base['start']} to {base['end']}")
    if "places" not in explicit and not POINT_PLURAL.search(q) and base.get("places"):
        kept.append(_names(base["places"]))
    if "measure" not in explicit and base.get("measure"):
        kept.append("deaths" if base["measure"] == "Deaths" else "cases")
    if base["op"] == prev.get("op"):
        kept.append(FRIENDLY.get(base["op"], base["op"]))
    note = f'Follow-up to "{last.question}"'
    if changed:
        note += ": changed " + ", ".join(dict.fromkeys(changed))
    if kept:
        note += "; kept " + ", ".join(dict.fromkeys(kept))
    return base, note
