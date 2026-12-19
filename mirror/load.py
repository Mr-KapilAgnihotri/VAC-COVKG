"""
Load the Turtle dumps into an on-disk pyoxigraph store: ONE NAMED GRAPH PER DUMP FILE.

    <https://bike-csecu.com/datasets/CovKG/graph/<folder>>   e.g. .../graph/spatioTemporalDataset
    <https://bike-csecu.com/datasets/CovKG/graph/cdw>        the schema (TBox), cdw.ttl

Why one graph per file:
  * a cuboid can be reloaded, counted or dropped on its own;
  * every dump repeats the shared dimension members (days, countries ...). With
    use_default_graph_as_union=True a join through a member matches once PER GRAPH, so sums are
    multiplied (x5 was measured). Analytical queries therefore run inside ONE cuboid's graph,
    which also enforces the paper's rule that cuboids do not join.

Lenient parsing: the dumps use IRIs with two '#' (ontology#Day#488), which RFC 3987 forbids.
lenient=True keeps them exactly as published. They cannot be written in SPARQL text, so queries
match members by their name literals (dayName, countryName) or with FILTER(STR(?x) = "...").
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pyoxigraph as ox

from . import config
from .fetch import read_manifest


def graph_name(ttl: Path, dumps_dir: Path) -> str:
    rel = ttl.relative_to(dumps_dir)
    return config.graph_for_folder(rel.parts[0] if len(rel.parts) > 1 else rel.stem)


def stats_path(mirror_dir: Path) -> Path:
    return mirror_dir / "load_stats.json"


def read_stats(mirror_dir: Path = config.MIRROR_DIR) -> dict:
    p = stats_path(mirror_dir)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"graphs": {}}


def dump_files(dumps_dir: Path, only: list[str] = ()) -> list[Path]:
    """Complete .ttl dumps, smallest first. Files whose size differs from the manifest are skipped."""
    expected = {(f["folder"], f["name"]): f["bytes"] for f in read_manifest(dumps_dir)}
    want = [w.lower() for w in only]
    out = []
    for f in sorted(dumps_dir.rglob("*.ttl"), key=lambda p: p.stat().st_size):
        rel = f.relative_to(dumps_dir)
        key = (rel.parts[0] if len(rel.parts) > 1 else "", f.name)
        if key in expected and expected[key] != f.stat().st_size:
            print(f"  WARN   {rel} is {f.stat().st_size} bytes, manifest says {expected[key]}: skipped")
            continue
        if not want or any(w in str(rel).lower() for w in want):
            out.append(f)
    return out


def count_observations(store: ox.Store) -> dict[str, dict]:
    """Observations per (graph, qb:dataSet). Counted per graph, so the union trap cannot inflate it."""
    rows = store.query(f"""SELECT ?g ?ds (COUNT(?o) AS ?n) WHERE {{ GRAPH ?g {{ ?o <{config.QB}dataSet> ?ds }} }}
                           GROUP BY ?g ?ds ORDER BY DESC(?n)""")
    return {r["g"].value: {"dataset": r["ds"].value, "observations": int(r["n"].value)} for r in rows}


def load(dumps_dir: Path = config.DUMPS_DIR, mirror_dir: Path = config.MIRROR_DIR,
         only: list[str] = (), rebuild: bool = False, quiet: bool = False) -> dict:
    say = (lambda *a, **k: None) if quiet else print
    if rebuild and mirror_dir.exists():
        shutil.rmtree(mirror_dir)
    mirror_dir.mkdir(parents=True, exist_ok=True)
    stats = read_stats(mirror_dir)
    files = dump_files(dumps_dir, only)
    if not files:
        raise FileNotFoundError(f"No complete .ttl dumps under {dumps_dir}: run python -m mirror.build --download")

    store = ox.Store(str(mirror_dir))
    for f in files:
        g = graph_name(f, dumps_dir)
        short = g.rsplit("/", 1)[-1]
        done = stats["graphs"].get(g)
        if done and done.get("bytes") == f.stat().st_size:
            say(f"  skip   {short:26} (already loaded)")
            continue
        if done:                                    # the file changed: replace that graph only
            store.clear_graph(ox.NamedNode(g))
        say(f"  load   {short:26} {f.stat().st_size/1e6:9,.1f} MB ...", flush=True)
        t0 = time.perf_counter()
        store.bulk_load(path=str(f), format=ox.RdfFormat.TURTLE, to_graph=ox.NamedNode(g), lenient=True)
        secs = time.perf_counter() - t0
        n = int(next(iter(store.query(f"SELECT (COUNT(*) AS ?n) WHERE {{ GRAPH <{g}> {{ ?s ?p ?o }} }}")))[0].value)
        stats["graphs"][g] = {"file": f.relative_to(dumps_dir).as_posix(), "bytes": f.stat().st_size,
                              "triples": n, "load_seconds": round(secs, 1),
                              "loaded": time.strftime("%Y-%m-%d %H:%M:%S")}
        say(f"         {n:,} triples in {secs:,.0f} s", flush=True)
        stats_path(mirror_dir).write_text(json.dumps(stats, indent=1), encoding="utf-8")

    store.optimize()
    per_graph = count_observations(store)
    for g, v in per_graph.items():
        if g in stats["graphs"]:
            stats["graphs"][g].update(v)
    stats["observations"] = {v["dataset"]: v["observations"] for v in per_graph.values()}
    stats["total_triples"] = sum(v["triples"] for v in stats["graphs"].values())
    stats_path(mirror_dir).write_text(json.dumps(stats, indent=1), encoding="utf-8")
    del store
    return stats
