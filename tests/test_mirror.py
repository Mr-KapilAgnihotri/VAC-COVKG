"""Phase 1: the mirror package (load, the union-graph trap, check against the paper, fetch parsing)."""
import json

import pyoxigraph as ox
import pytest

from mirror import build, check, config, fetch, load

ST = config.graph_for_folder("spatioTemporalDataset")
VH = config.graph_for_folder("vaccineHesitancyDataset")
P = f"""PREFIX qb: <{config.QB}>
PREFIX cp: <{config.COV_PROPERTY}>
PREFIX ca: <{config.COV_ATTRIBUTE}>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
"""


def rows(mirror_dir, q, **kw):
    s = ox.Store.read_only(str(mirror_dir))
    return [[t.value if t is not None else None for t in r] for r in s.query(P + q, **kw)]


# ---------- loading ----------

def test_one_named_graph_per_dump(loaded):
    _, _, stats = loaded
    assert set(stats["graphs"]) == {config.SCHEMA_GRAPH, ST, VH}
    assert stats["graphs"][ST]["observations"] == 3
    assert stats["graphs"][VH]["observations"] == 2
    assert stats["total_triples"] == sum(g["triples"] for g in stats["graphs"].values())


def test_double_hash_iris_are_kept_as_published(loaded):
    _, m, _ = loaded
    r = rows(m, f"""SELECT ?d WHERE {{ GRAPH <{ST}> {{ ?x ca:dayName ?d
               FILTER(STR(?x) = "http://bike-csecu.com/datasets/covid/cdw/ontology#Day#2") }} }}""")
    assert r == [["2020-01-02"]]


def test_union_graph_inflates_joins_but_one_graph_does_not(loaded):
    """Why analytical queries must stay inside one cuboid's graph."""
    _, m, _ = loaded
    q = """SELECT (COUNT(*) AS ?n) WHERE { %s { ?o qb:dataSet ?ds ; cp:day ?day . ?day ca:dayName ?dn } %s }"""
    union = rows(m, q % ("", ""), use_default_graph_as_union=True)[0][0]
    in_graph = rows(m, q % (f"GRAPH <{ST}> {{", "}"))[0][0]
    assert in_graph == "3"
    assert union == "10"     # 5 observations x 2 graphs that repeat the day members


def test_mixed_grain_rolls_up_to_country(loaded):
    """Bavaria is recorded at Admin1, Roma at Admin2: COALESCE(adm2 -> inAdm1, adm1) finds both."""
    _, m, _ = loaded
    r = rows(m, f"""SELECT ?cn (SUM(xsd:decimal(?c)) AS ?conf) WHERE {{ GRAPH <{ST}> {{
                 ?o qb:dataSet ?ds ; cp:Confirmed ?c ; cp:adm1 ?a1o ; cp:adm2 ?a2 .
                 OPTIONAL {{ ?a2 ca:inAdm1 ?viaA2 }}
                 BIND(COALESCE(?viaA2, ?a1o) AS ?a1)
                 ?a1 ca:inCountry ?cty . ?cty ca:countryName ?cn }} }} GROUP BY ?cn ORDER BY ?cn""")
    assert r == [["Germany", "180"], ["Italy", "40"]]


def test_empty_measure_strings_must_be_guarded(loaded):
    _, m, _ = loaded
    unguarded = rows(m, f"""SELECT (SUM(xsd:decimal(?d)) AS ?s) WHERE {{ GRAPH <{ST}> {{ ?o cp:Deaths ?d }} }}""")
    guarded = rows(m, f"""SELECT (SUM(xsd:decimal(?d)) AS ?s) WHERE {{ GRAPH <{ST}> {{ ?o cp:Deaths ?d FILTER(?d != "") }} }}""")
    assert unguarded[0][0] is None          # one "" poisons the whole SUM
    assert guarded == [["3"]]


def test_reload_skips_unchanged_and_replaces_changed(loaded):
    dumps, m, stats = loaded
    again = load.load(dumps, m, quiet=True)
    assert again["graphs"][ST]["loaded"] == stats["graphs"][ST]["loaded"]
    f = dumps / "vaccineHesitancyDataset" / "vaccineHesitancyFact_tabox.ttl"
    f.write_text(f.read_text(encoding="utf-8").rsplit("\n<http://bike-csecu.com/datasets/covid/vacc", 1)[0] + "\n",
                 encoding="utf-8")       # drop the last observation
    changed = load.load(dumps, m, quiet=True)
    assert changed["graphs"][VH]["observations"] == 1      # old graph cleared, not appended to
    assert changed["graphs"][ST]["observations"] == 3


def test_incomplete_download_is_not_loaded(dumps, tmp_path):
    f = dumps / "vaccineHesitancyDataset" / "vaccineHesitancyFact_tabox.ttl"
    fetch.write_manifest([{"folder": "vaccineHesitancyDataset", "name": f.name, "bytes": f.stat().st_size + 1}], dumps)
    stats = load.load(dumps, tmp_path / "m", quiet=True)
    assert VH not in stats["graphs"] and ST in stats["graphs"]


def test_no_dumps_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="--download"):
        load.load(tmp_path / "empty", tmp_path / "m", quiet=True)


# ---------- check against the paper ----------

@pytest.mark.parametrize("actual,ref,verdict", [
    (2_316_587, 2.32, "match"),          # the real spatiotemporal count
    (43_780_769, 43.75, "close"),        # the real triple count: 0.07 % off
    (2_000_000, 2.32, "FAIL"),
    (0, 2.32, "missing"),
    (None, None, "missing"),
    (1_918, None, "no-reference"),
])
def test_judge(actual, ref, verdict):
    assert check.judge(actual, ref) == verdict


def test_check_real_numbers_pass():
    """The numbers measured on the full mirror (27 Nov 2026) pass the check."""
    real = {"spatioTemporalDataset": 2_316_587, "urbanicityDataset": 1_572_241, "weatherDataset": 1_336_647,
            "airPollutionDataset": 157_662, "comorbidityDataset": 27_846, "placeOfDeathDataset": 8_394,
            "ethnicityDataset": 7_311, "vaccineHesitancyDataset": 2_425, "occupationDataset": 1_918}
    stats = {"graphs": {config.graph_for_folder(k): {"observations": v} for k, v in real.items()},
             "total_triples": 43_780_769}
    stats["graphs"][config.SCHEMA_GRAPH] = {"triples": 1_079}
    results = check.check(stats)
    assert all(r.ok for r in results), [r.line() for r in results if not r.ok]


def test_check_flags_missing_cuboids(loaded):
    _, _, stats = loaded
    bad = {r.item for r in check.check(stats) if not r.ok}
    assert "weatherDataset" in bad and "spatioTemporalDataset" in bad    # 3 obs is not 2.32 M


def test_build_exit_code_gates_on_the_check(dumps, tmp_path, capsys):
    code = build.main(["--dumps", str(dumps), "--mirror", str(tmp_path / "m"), "--no-probe"])
    assert code == 1 and "FAIL" in capsys.readouterr().out


# ---------- fetch (no network) ----------

APACHE = """<html><body><h1>Index of /datasets/CovKG</h1><table>
<tr><th><a href="?C=N;O=D">Name</a></th></tr>
<tr><td><a href="/datasets/">Parent Directory</a></td></tr>
<tr><td><a href="airPollutionDataset/">airPollutionDataset/</a></td></tr>
<tr><td><a href="cdw.ttl">cdw.ttl</a></td></tr>
<tr><td><a href="query/">query/</a></td></tr>
<tr><td><a href="https://elsewhere.example/">x</a></td></tr></table></body></html>"""


def test_parse_index_keeps_only_entries():
    assert fetch.parse_index(APACHE) == ["airPollutionDataset/", "cdw.ttl", "query/"]


def test_local_path_and_completeness(tmp_path):
    f = {"folder": "weatherDataset", "name": "weatherFact_tabox.ttl", "bytes": 3}
    p = fetch.local_path(f, tmp_path)
    assert p == tmp_path / "weatherDataset" / "weatherFact_tabox.ttl"
    assert not fetch.is_complete(f, tmp_path)
    p.parent.mkdir()
    p.write_bytes(b"abc")
    assert fetch.is_complete(f, tmp_path)


# ---------- probe on the mirror ----------

def test_probe_runs_offline_on_the_mirror(loaded, tmp_path):
    from mirror import probe
    _, m, _ = loaded
    out = tmp_path / "probe.json"
    assert probe.main(["--mirror", str(m), "--out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))["results"]
    assert not [k for k, v in res.items() if v.get("error")]
    assert len({r["ds"] for r in res["datasets"]["rows"]}) == 10      # the real cdw.ttl is the fixture schema
    assert any(r["name"] == "Germany" for r in res["countries"]["rows"])
