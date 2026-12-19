"""
BENCHMARK: the same SPARQL on three backends, plus the whole answer path.

    python benchmarks\\run_benchmark.py            -> benchmarks/results.json + benchmarks/results.md
    python benchmarks\\run_benchmark.py --quick    -> the small questions only

Backends
  mirror   LocalEngine: pyoxigraph in-process, no cache
  http     RemoteEngine -> tools/sparql_server.py (SPARQL 1.1 Protocol, JSON results) over the same
           mirror on 127.0.0.1. The public CovKG endpoint is gone (404), so this measures what the
           remote path costs in itself; a real remote server adds network round trips and shared load,
           so these numbers are a LOWER bound for "remote".
  cache    the SQLite result cache in front of the mirror (second identical request)

Method: the questions go through the real NLU (rules only, no LLM: its latency is measured separately and
costs credits) to get the real SPARQL. Each query runs 3 times per backend, mirror and http alternating,
so operating-system file caching favours neither; we report the first run and the median. Every http
result is compared with the mirror result (identical DataFrames), so "interchangeable" is checked, not
assumed. Timings are wall-clock seconds on this machine (see results.json for the environment).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ["USE_LLM"] = "false"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from backend.answer import Assistant  # noqa: E402
from backend.catalog import Catalog  # noqa: E402
from backend.entities import EntityLinker  # noqa: E402
from backend.nlu import understand  # noqa: E402
from backend import query_builder as qb  # noqa: E402
from store import Store, with_prefixes  # noqa: E402
from store.cache import ResultCache  # noqa: E402
from store.core import to_frame  # noqa: E402
from store.local import LocalEngine  # noqa: E402
from store.remote import RemoteEngine  # noqa: E402
import tools.sparql_server as srv  # noqa: E402

MIRROR = ROOT / "data" / "mirror"
OUT = Path(__file__).parent
QUESTIONS = [   # (label, question, size class)
    ("small", "Daily cases in Bavaria in November 2021"),
    ("small", "Top 10 German states by cases in 2021"),
    ("small", "Monthly cases in India in 2021"),
    ("small", "Compare Italy, Germany and India in 2021"),
    ("small", "What share of US deaths happened in nursing homes?"),
    ("small", "PM2.5 bands in South Africa"),
    ("small", "Deaths in the United States by race"),
    ("large", "Which US states had the most cases?"),
    ("large", "Share of cases by country in 2021"),
]
RUNS = 3


def frame(raw) -> pd.DataFrame:
    df = to_frame(raw)
    return df.sort_values(list(df.columns)).reset_index(drop=True)


def timed(engine, q: str):
    t0 = time.perf_counter()
    raw, _ = engine.run(q, timeout=1800)
    return time.perf_counter() - t0, raw


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    questions = [q for q in QUESTIONS if not a.quick or q[0] == "small"]

    cat = Catalog.load()
    linker = EntityLinker(cat)
    mirror = LocalEngine(MIRROR, timeout=1800)
    server = srv.serve(str(MIRROR), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    http = RemoteEngine(f"http://127.0.0.1:{server.server_address[1]}/sparql", timeout=1800)
    cache_path = Path(tempfile.mkdtemp()) / "bench_cache.sqlite"

    results = []
    for size, question in questions:
        u = understand(question, linker, cat)
        plans = [qb.validate(p, cat) for p in u.plans]
        queries = [with_prefixes(part.sparql) for p in plans for part in qb.build(p, cat)[0]]
        row = {"question": question, "size": size, "queries": len(queries), "mirror": [], "http": [],
               "rows": 0, "identical": True}
        print(f"\n{question}  ({len(queries)} quer{'y' if len(queries) == 1 else 'ies'})", flush=True)
        for run in range(RUNS):
            tm = th = 0.0
            for q in queries:
                dm, rm = timed(mirror, q)
                dh, rh = timed(http, q)
                tm, th = tm + dm, th + dh
                if run == 0:
                    row["rows"] += len(rm.rows)
                    try:
                        pd.testing.assert_frame_equal(frame(rm), frame(rh), check_dtype=False)
                    except AssertionError:
                        row["identical"] = False
            row["mirror"].append(round(tm, 3))
            row["http"].append(round(th, 3))
            print(f"  run {run + 1}: mirror {tm:7.2f} s   http {th:7.2f} s", flush=True)
        # cache: a fresh SQLite cache; the first call fills it, the second is the measured hit
        store = Store(mirror, ResultCache(cache_path))
        for q in queries:
            store.select(q, timeout=1800)
        t0 = time.perf_counter()
        for q in queries:
            assert store.select(q).cached
        row["cache_hit"] = round(time.perf_counter() - t0, 4)
        # the whole answer path with a warm cache: NLU + cache + facts + template text + chart
        bot = Assistant(store, cat)
        t0 = time.perf_counter()
        ans = bot.ask(question, None)
        row["answer_warm"] = round(time.perf_counter() - t0, 3)
        row["answer_chart"] = ans.chart_kind
        for k in ("mirror", "http"):
            row[f"{k}_first"] = row[k][0]
            row[f"{k}_median"] = round(statistics.median(row[k]), 3)
        row["http_overhead_pct"] = (round(100 * (row["http_median"] / row["mirror_median"] - 1), 1)
                                    if row["mirror_median"] > 0 else None)
        print(f"  cache hit {row['cache_hit'] * 1000:.1f} ms; whole answer (warm) {row['answer_warm']:.2f} s; "
              f"rows {row['rows']}; identical {row['identical']}", flush=True)
        results.append(row)
    server.shutdown()

    env = {"date": time.strftime("%Y-%m-%d %H:%M"), "python": platform.python_version(),
           "platform": platform.platform(), "processor": platform.processor(),
           "cpu_count": os.cpu_count(), "mirror_triples": json.loads((MIRROR / "load_stats.json").read_text())["total_triples"],
           "runs": RUNS}
    (OUT / "results.json").write_text(json.dumps({"environment": env, "results": results}, indent=1), encoding="utf-8")
    write_markdown(env, results)
    print(f"\n-> {OUT / 'results.md'}")
    return 0


def write_markdown(env: dict, results: list[dict]) -> None:
    lines = [
        "# Benchmark: mirror vs HTTP endpoint vs cache",
        "",
        f"Run {env['date']} · Python {env['python']} · {env['platform']} · {env['cpu_count']} CPUs · "
        f"mirror of {env['mirror_triples']:,} triples · {env['runs']} runs per backend (median shown, first run in brackets).",
        "",
        "| Question | Queries | Rows | Mirror (s) | HTTP endpoint (s) | HTTP overhead | Cache hit (ms) | Whole answer, warm (s) | Same result |",
        "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        lines.append(f"| {r['question']} | {r['queries']} | {r['rows']:,} | {r['mirror_median']:.2f} ({r['mirror_first']:.2f}) | "
                     f"{r['http_median']:.2f} ({r['http_first']:.2f}) | "
                     f"{'' if r['http_overhead_pct'] is None else ('+' if r['http_overhead_pct'] >= 0 else '') + str(r['http_overhead_pct']) + ' %'} | "
                     f"{r['cache_hit'] * 1000:.1f} | {r['answer_warm']:.2f} | {'yes' if r['identical'] else 'NO'} |")
    lines += [
        "",
        "**HTTP endpoint** = the same mirror behind `tools/sparql_server.py` on 127.0.0.1 (the public CovKG "
        "endpoint answers 404). It shows the cost of the SPARQL protocol itself; a real remote server adds network "
        "round trips and shared load, so its times would be higher.",
        "",
        "**Whole answer, warm** = understanding the question + reading the cached result + facts + template text + "
        "Plotly figure. With the LLM switched on, add about 0.6-1.3 s per call for Groq and 1-3 s for Anthropic "
        "Haiku 4.5 (measured in phase 5; a question uses one parse call and one narration call, both cached after "
        "the first time).",
    ]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
