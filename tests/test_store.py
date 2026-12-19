"""Phase 2: the store (typed frames, normalisation, local + remote engines, cache, factory). Offline."""
import io
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from mirror import config
from store import QueryError, QueryTimeout, Store, StoreError, make_store, with_prefixes
from store.cache import ResultCache
from store.core import RawResult, Term, check_read_only, normalise, query_key, to_frame
from store.local import LocalEngine
from store.remote import RemoteEngine, parse_sparql_json

RECORDED = Path(__file__).parent / "fixtures" / "recorded"
ST = config.graph_for_folder("spatioTemporalDataset")

# The query the recorded remote answer belongs to. Mixed grain: COALESCE(adm2 -> inAdm1, adm1).
COUNTRY_SUM = f"""SELECT ?country (SUM(xsd:decimal(?c)) AS ?confirmed) (MIN(?dn) AS ?first_day)
WHERE {{ GRAPH <{ST}> {{
  ?o qb:dataSet ?ds ; cp:Confirmed ?c ; cp:adm1 ?a1o ; cp:adm2 ?a2 ; cp:day ?day .
  ?day ca:dayName ?dn .
  OPTIONAL {{ ?a2 ca:inAdm1 ?viaA2 }}
  BIND(COALESCE(?viaA2, ?a1o) AS ?a1)
  ?a1 ca:inCountry ?cty . ?cty ca:countryName ?country
  FILTER(?c != "") }} }}
GROUP BY ?country ORDER BY ?country"""


@pytest.fixture
def engine(loaded):
    return LocalEngine(loaded[1], timeout=10)


@pytest.fixture
def store(engine, tmp_path):
    return Store(engine, ResultCache(tmp_path / "cache.sqlite"))


# ---------- core ----------

def test_normalise_collapses_layout_but_keeps_literals_and_iris():
    a = 'SELECT ?x\n  WHERE {  ?x  ca:name  "New   York" .\n FILTER(STR(?x) = "http://e/o#Day#2") }'
    b = 'SELECT ?x WHERE { ?x ca:name "New   York" . FILTER(STR(?x) = "http://e/o#Day#2") }'
    assert normalise(a) == b
    assert normalise("SELECT * WHERE { <http://e/o#A#1>   ?p ?o FILTER(?o <  3) }") == \
        "SELECT * WHERE { <http://e/o#A#1> ?p ?o FILTER(?o < 3) }"


def test_query_key_ignores_layout_not_content():
    assert query_key("SELECT  ?x WHERE {?x ?p ?o}", "b") == query_key("SELECT ?x\nWHERE {?x ?p ?o}", "b")
    assert query_key('SELECT ?x WHERE {?x ?p "a"}', "b") != query_key('SELECT ?x WHERE {?x ?p "b"}', "b")
    assert query_key("SELECT ?x WHERE {?x ?p ?o}", "mirror") != query_key("SELECT ?x WHERE {?x ?p ?o}", "remote")


@pytest.mark.parametrize("q", ["INSERT DATA { <a> <b> <c> }", "DROP GRAPH <g>", "CLEAR ALL", "nonsense"])
def test_updates_are_refused(q):
    with pytest.raises(QueryError):
        check_read_only(q)


def test_words_inside_literals_do_not_trip_the_guard():
    check_read_only('SELECT ?x WHERE { ?x ?p "DELETE me" }')


def test_to_frame_types_columns():
    xsd = "http://www.w3.org/2001/XMLSchema#"
    raw = RawResult(["n", "v", "day", "name", "iri", "forced"], [
        [Term("literal", "3", xsd + "integer"), Term("literal", "1.5", xsd + "decimal"),
         Term("literal", "2020-01-01", xsd + "string"), Term("literal", "Italy", xsd + "string"),
         Term("uri", "http://e/o#Day#1"), Term("literal", "8096", xsd + "string")],
        [None, Term("literal", "2", xsd + "integer"), Term("literal", "2020-01-02"), None, None,
         Term("literal", "", xsd + "string")]])
    df = to_frame(raw, {"forced": "number"})
    assert str(df["n"].dtype) == "Int64" and df["n"].isna().tolist() == [False, True]
    assert str(df["v"].dtype) == "Float64" and df["v"].tolist() == [1.5, 2.0]     # int + decimal -> float
    assert pd.api.types.is_datetime64_any_dtype(df["day"])
    assert str(df["name"].dtype) == "string" and df["iri"][0] == "http://e/o#Day#1"
    assert df["forced"].tolist()[0] == 8096.0 and pd.isna(df["forced"][1])        # "" -> missing


def test_with_prefixes_adds_only_what_is_used_and_undeclared():
    q = with_prefixes("PREFIX cp: <http://x#>\nSELECT ?a WHERE { ?a cp:p ?b ; ca:q ?c FILTER(xsd:decimal(?b) > 1) }")
    assert "PREFIX ca:" in q and "PREFIX xsd:" in q
    assert q.count("PREFIX cp:") == 1 and "PREFIX qb:" not in q
    assert with_prefixes("SELECT * WHERE { <http://e/o#A#1> ?p ?o }").startswith("SELECT")


# ---------- local engine ----------

def test_local_country_sum_is_typed(store):
    res = store.select(COUNTRY_SUM)
    assert res.source == "mirror" and not res.cached
    assert res.df["country"].tolist() == ["Germany", "Italy"]
    assert res.df["confirmed"].tolist() == [180.0, 40.0]
    assert pd.api.types.is_datetime64_any_dtype(res.df["first_day"])


def test_default_graph_is_empty_so_a_forgotten_graph_returns_nothing(store):
    res = store.select("SELECT (COUNT(*) AS ?n) WHERE { ?o qb:dataSet ?ds }")
    assert res.df["n"].tolist() == [0]


def test_ask_query(store):
    assert store.select(f"ASK {{ GRAPH <{ST}> {{ ?c ca:countryName \"Germany\" }} }}").df["ask"].tolist() == [True]


def test_syntax_error_is_a_query_error(store):
    with pytest.raises(QueryError, match="syntax"):
        store.select("SELECT ?x WHERE { ?x ")


def test_row_limit(loaded):
    eng = LocalEngine(loaded[1], max_rows=3)
    with pytest.raises(QueryError, match="LIMIT"):
        eng.run(f"SELECT * WHERE {{ GRAPH <{ST}> {{ ?s ?p ?o }} }}")


def test_timeout(engine, monkeypatch):
    monkeypatch.setattr(engine, "_run", lambda q: time.sleep(2))
    t0 = time.perf_counter()
    with pytest.raises(QueryTimeout):
        engine.run("SELECT * WHERE { ?s ?p ?o }", timeout=0.3)
    assert time.perf_counter() - t0 < 1.5


def test_missing_mirror(tmp_path):
    with pytest.raises(StoreError, match="mirror.build"):
        LocalEngine(tmp_path / "nothing")


# ---------- remote engine (recorded responses) ----------

class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def recorded(monkeypatch, name, seen=None):
    def fake(req, timeout=None):
        if seen is not None:
            seen.append(req)
        return FakeResponse((RECORDED / name).read_bytes())
    monkeypatch.setattr(urllib.request, "urlopen", fake)


def test_remote_and_local_give_the_same_frame(monkeypatch, store):
    seen = []
    recorded(monkeypatch, "country_confirmed.json", seen)
    remote = Store(RemoteEngine("https://example.test/sparql")).select(COUNTRY_SUM)
    local = store.select(COUNTRY_SUM)
    pd.testing.assert_frame_equal(remote.df, local.df)
    assert remote.source == "remote"
    body = seen[0].data.decode()
    assert "query=" in body and "PREFIX+xsd" in body          # prefixes were added before sending


def test_remote_errors(monkeypatch):
    def bad_request(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad", {}, io.BytesIO(b"Virtuoso 37000 syntax"))
    monkeypatch.setattr(urllib.request, "urlopen", bad_request)
    with pytest.raises(QueryError, match="400"):
        RemoteEngine("https://example.test/sparql").run("SELECT * WHERE { ?s ?p ?o }")

    def slow(req, timeout=None):
        raise urllib.error.URLError(TimeoutError("timed out"))
    monkeypatch.setattr(urllib.request, "urlopen", slow)
    with pytest.raises(QueryTimeout):
        RemoteEngine("https://example.test/sparql").run("SELECT * WHERE { ?s ?p ?o }")


def test_parse_ask_and_language_literals():
    assert parse_sparql_json({"head": {}, "boolean": True}).rows[0][0].value == "true"
    raw = parse_sparql_json({"head": {"vars": ["l"]}, "results": {"bindings": [
        {"l": {"type": "literal", "value": "Deutschland", "xml:lang": "de"}}]}})
    assert raw.rows[0][0].lang == "de" and raw.rows[0][0].datatype is None


# ---------- cache ----------

def test_cache_hit_returns_the_same_frame(store):
    first = store.select(COUNTRY_SUM)
    second = store.select(COUNTRY_SUM.replace("\n", "\n   "))          # same query, other layout
    assert not first.cached and second.cached
    pd.testing.assert_frame_equal(first.df, second.df)
    assert store.cache.stats()["hits"] == 1


def test_cache_bypass_and_invalidation_on_rebuild(store, loaded):
    store.select(COUNTRY_SUM)
    assert not store.select(COUNTRY_SUM, use_cache=False).cached
    stats_file = loaded[1] / "load_stats.json"
    stats_file.write_text(stats_file.read_text(encoding="utf-8"), encoding="utf-8")   # "rebuilt": new mtime
    time.sleep(0.01)
    assert not store.select(COUNTRY_SUM).cached


def test_cache_persists_across_processes(store, tmp_path):
    store.select(COUNTRY_SUM)
    store.cache.close()
    again = Store(store.engine, ResultCache(tmp_path / "cache.sqlite"))
    assert again.select(COUNTRY_SUM).cached


# ---------- factory ----------

def test_make_store_from_settings(loaded, tmp_path, monkeypatch):
    monkeypatch.setenv("COVKG_MIRROR_DIR", str(loaded[1]))
    monkeypatch.setenv("STORE_CACHE", str(tmp_path / "c.sqlite"))
    s = make_store("local")
    assert s.source == "mirror" and s.cache is not None
    monkeypatch.setenv("STORE_CACHE", "off")
    assert make_store("local").cache is None


def test_make_store_rejects_bad_settings(monkeypatch):
    monkeypatch.delenv("SPARQL_ENDPOINT", raising=False)
    with pytest.raises(StoreError, match="SPARQL_ENDPOINT"):
        make_store("remote")
    with pytest.raises(StoreError, match="unknown"):
        make_store("neo4j")


def test_zero_rows(store):
    res = store.select(f'SELECT ?c WHERE {{ GRAPH <{ST}> {{ ?c ca:countryName "Atlantis" }} }}')
    assert res.df.empty and list(res.df.columns) == ["c"]


def test_remote_engine_over_a_real_http_endpoint(loaded):
    """The SAME queries over the SPARQL protocol give the SAME frame: the backend is interchangeable."""
    import threading

    import tools.sparql_server as srv
    server = srv.serve(str(loaded[1]), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_address[1]}/sparql"
    try:
        remote = Store(RemoteEngine(url)).select(COUNTRY_SUM)   # conftest allows 127.0.0.1 only
        local = Store(LocalEngine(loaded[1])).select(COUNTRY_SUM)
        pd.testing.assert_frame_equal(remote.df, local.df)
        with pytest.raises(QueryError, match="400"):
            RemoteEngine(url).run("SELECT * WHERE { ?s ")
    finally:
        server.shutdown()
