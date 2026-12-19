"""Phase 3: the catalog is generated from the graph (TBox + data facts + measure semantics)."""
import pytest

from backend import schema_sync as ss
from store import Store
from store.local import LocalEngine

CP = "http://bike-csecu.com/datasets/covid/cdw/covProperty#"
CA = "http://bike-csecu.com/datasets/covid/cdw/covAttribute#"
ON = "http://bike-csecu.com/datasets/covid/cdw/ontology#"


@pytest.fixture
def store(loaded):
    return Store(LocalEngine(loaded[1]))


@pytest.fixture
def schema(store):
    return ss.build_schema(ss.read_tbox(store))


# ---------- TBox ----------

def test_schema_read_from_the_real_tbox(schema):
    assert len(schema["datasets"]) == 10
    assert schema["levels"]["adm2"]["parent"] == {"level": "adm1", "rollup": CA + "inAdm1"}
    assert schema["dimensions"]["geography"]["levels"] == ["adm2", "adm1", "country", "continent"]
    assert schema["dimensions"]["time"]["levels"] == ["day", "month", "year"]
    assert schema["levels"]["country"]["name_attr"] == CA + "countryName"
    assert schema["levels"]["humidity"]["name_attr"] == CA + "humidityPartitionName"   # not "<level>Name"
    assert "sum" in schema["measures"]["Confirmed"]["aggregates"]


def test_rollup_path_and_chain(schema):
    lv = schema["levels"]
    assert ss.rollup_path(lv, "adm2", "country") == [CA + "inAdm1", CA + "inCountry"]
    assert ss.rollup_path(lv, "day", "year") == [CA + "inMonth", CA + "inYear"]
    assert ss.rollup_path(lv, "country", "country") == []
    assert ss.rollup_path(lv, "country", "adm2") is None
    assert ss.chain("?m", [CA + "inAdm1", CA + "inCountry"], "?c") == \
        f"?m <{CA}inAdm1> ?m_0 . ?m_0 <{CA}inCountry> ?c ."


def test_local_names_with_double_hash():
    assert ss.local(ON + "ADM1#231") == "231"
    assert ss.local(CP + "Confirmed") == "Confirmed"
    assert ss.cuboid_key("http://bike-csecu.com/datasets/covid/cdw/data#spatioTemporalDataset") == "spatiotemporal"


def test_time_key_sorts_months():
    keys = sorted(["20-Oct", "21-Jan", "20-Feb"], key=lambda n: ss.time_key("month", n))
    assert keys == ["20-Feb", "20-Oct", "21-Jan"]
    assert ss.time_key("day", "2020-01-02") == "2020-01-02"


# ---------- measure semantics ----------

@pytest.mark.parametrize("values,kind", [
    ([1, 3, 3, 7, 9, 12, 15, 15, 20, 26, 30, 31], "cumulative"),
    (list(range(0, 50, 2)) + [47] + list(range(50, 80, 3)), "cumulative"),   # one correction in 35 changes
    ([5, 2, 7, 3, 8, 1, 6, 9, 4, 7, 2, 5], "per_period"),
    ([1, 2, 3], "unknown"),
    ([1, 2, 3, 4, 5, 4, 6, 7, 6, 8, 9, 10, 11, 12, 11, 13, 14, 15, 16, 17, 18], "mixed"),   # 3 falls in 20
])
def test_classify(values, kind):
    assert ss.classify(values)["kind"] == kind


def test_sync_classifies_each_country(synthetic):
    store, stats = synthetic
    catalog, index = ss.sync(store, stats, log=lambda *a: None)
    st = catalog["cuboids"]["spatiotemporal"]
    assert st["countries"] == {"Germany": ["adm1"], "Italy": ["adm2"]}       # mixed grain found from the data
    sem = st["measure_semantics"]
    assert sem["Confirmed"]["Germany"]["kind"] == "per_period"
    assert sem["Confirmed"]["Italy"]["kind"] == "cumulative"
    assert sem["Confirmed"]["Italy"]["grain"] == "adm2"
    assert sem["Deaths"]["Italy"]["kind"] == "cumulative"
    assert sem["Deaths"]["Germany"]["kind"] == "unknown"                      # all empty -> no changes


# ---------- the whole catalog on the fixture ----------

def test_sync_on_fixture(store, loaded):
    catalog, index = ss.sync(store, loaded[2], log=lambda *a: None)
    cub = catalog["cuboids"]
    assert set(cub) == {"airpollution", "climate", "comorbidity", "ethnicity", "occupation", "placeofdeath",
                        "spatiotemporal", "urbanicity", "vaccinehesitancy", "weather"}
    st = cub["spatiotemporal"]
    assert st["has_data"] and st["observations"] == 3 and st["folder"] == "spatioTemporalDataset"
    assert st["geo_levels"] == ["adm2", "adm1"] and st["time_level"] == "day"
    assert st["countries"] == {"Germany": ["adm1"], "Italy": ["adm2"]}
    assert st["measure_fill"]["Deaths"] == {"values": 3, "filled": 1, "share": 0.333}
    assert not cub["climate"]["has_data"] and cub["climate"]["graph"] is None
    assert cub["vaccinehesitancy"]["other_levels"] == ["hesitancyScore"]
    assert catalog["countries"] == ["Germany", "Italy"]

    roma = next(m for m in index["members"] if m["name"] == "Roma")
    assert roma["level"] == "adm2" and roma["parent"] == ON + "ADM1#7"
    assert roma["graphs"] == ["spatioTemporalDataset", "vaccineHesitancyDataset"]
    assert not any(m["level"] == "day" for m in index["members"])


def test_catalog_accessors(synthetic):
    from backend.catalog import Catalog, CatalogError
    store, stats = synthetic
    data, index = ss.sync(store, stats, log=lambda *a: None)
    cat = Catalog(data, index["members"])
    assert cat.cuboids_with_data() == ["airpollution", "comorbidity", "occupation", "placeofdeath", "spatiotemporal",
                                      "vaccinehesitancy", "weather"]
    assert cat.grain("spatiotemporal", "Italy") == ["adm2"]
    assert cat.semantics("spatiotemporal", "Confirmed", "Italy") == "cumulative"
    assert cat.semantics("spatiotemporal", "Confirmed", "Atlantis") == "unknown"
    assert cat.semantics_summary("spatiotemporal", "Confirmed") == {"cumulative": ["Italy"], "per_period": ["Germany"]}
    assert cat.ancestors("adm2") == ["adm1", "country", "continent"]
    assert cat.rollup("adm1", "country") == [CA + "inCountry"]
    assert cat.member_path(ON + "ADM2#70") == ["Roma", "Lazio", "Italy"]
    with pytest.raises(CatalogError, match="known"):
        cat.cuboid("covid")


def test_tbox_typo_is_repaired_and_recorded(schema):
    assert schema["levels"]["pollution"]["parent"]["level"] == "pollutant"
    assert "pollutants" not in schema["levels"]
    assert schema["repairs"] == ["hierarchy step parent 'pollutants' is not a declared level; used 'pollutant'"]
