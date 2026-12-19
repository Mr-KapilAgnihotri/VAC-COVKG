"""Tests run offline: no LLM, no network, no real mirror. A tiny Turtle fixture stands in for CovKG."""
import os
import shutil
import urllib.request
from pathlib import Path

import pytest

os.environ["USE_LLM"] = "false"

FIXTURE_DUMPS = Path(__file__).parent / "fixtures" / "mini_dumps"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No internet in tests; only a server the test itself starts on 127.0.0.1 may be reached."""
    real = urllib.request.urlopen

    def guarded(req, *a, **k):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.startswith("http://127.0.0.1:"):
            return real(req, *a, **k)
        raise RuntimeError(f"network access in a test: {url}")
    monkeypatch.setattr(urllib.request, "urlopen", guarded)


@pytest.fixture
def dumps(tmp_path) -> Path:
    """A writable copy of the fixture dumps (some tests change a file)."""
    d = tmp_path / "dumps"
    shutil.copytree(FIXTURE_DUMPS, d)
    return d


@pytest.fixture
def loaded(dumps, tmp_path):
    """(dumps_dir, mirror_dir, stats) after loading the fixture."""
    from mirror import load
    mirror_dir = tmp_path / "mirror"
    stats = load.load(dumps, mirror_dir, quiet=True)
    return dumps, mirror_dir, stats


# --------------------------------------------------------------------------- synthetic cube
CP = "http://bike-csecu.com/datasets/covid/cdw/covProperty#"
CA = "http://bike-csecu.com/datasets/covid/cdw/covAttribute#"
ON = "http://bike-csecu.com/datasets/covid/cdw/ontology#"
QB4O = "http://purl.org/qb4olap/cubes#"
DAYS = 20


def daily(i: int) -> int:
    """Germany's daily new cases on day i; Italy's running total grows by 2 x daily(i)."""
    return [5, 2, 7, 3, 8, 1, 6, 9, 4, 7][i % 10]


def hesitancy(i: int, band: str) -> int:
    return (i % 3 + 1) * (1 if band == "Low" else 2)


def pm25_band(i: int) -> str:
    return "Good" if i % 2 else "Bad"


def no2_band(i: int) -> str:
    return "Good" if i % 3 else "Bad"


# comorbidity, Bavaria, January 2020: each record holds age groups AND the all-ages total (the largest value),
# as in the real CDC data; the conditions OVERLAP (one death can mention several)
COMORBIDITY = {"Diabetes": ["20", "25", "45"], "Influenza and pneumonia": ["10", "4", "16", "30"], "Sepsis": ["8"]}
COMORBIDITY_TOTALS = {"Diabetes": 45, "Influenza and pneumonia": 30, "Sepsis": 8}
PLACE_OF_DEATH_TOTAL = 30 + 12 + 5 + 4          # every death in the place-of-death data, counted once


def synthetic_dumps(root: Path, days: int = DAYS, spike_day: int | None = None, traps: bool = False) -> Path:
    """Italy (Roma, Admin2 grain): RUNNING TOTAL. Germany (Bavaria, Admin1 grain): DAILY counts.
    vaccineHesitancy: Bavaria, two score bands per day with DIFFERENT values (layout "split").
    airPollution: Bavaria, one observation per pollutant per day, the SAME count copied (layout "replicated").
    placeOfDeath: Bavaria, January 2020, MIXED GRAIN: deaths recorded by subtype (Inpatient, Nursing home)
    and one record with only a type (Other), as in the real US data."""
    d = root / "synthetic"
    (d / "spatioTemporalDataset").mkdir(parents=True)
    (d / "vaccineHesitancyDataset").mkdir()
    (d / "airPollutionDataset").mkdir()
    (d / "placeOfDeathDataset").mkdir()
    (d / "comorbidityDataset").mkdir()
    shutil.copy(FIXTURE_DUMPS / "cdw.ttl", d / "cdw.ttl")
    members = [f'<{ON}Day#{i}> <{QB4O}memberOf> <{CP}day> ; <{CA}dayName> "2020-01-{i:02d}" ; <{CA}inMonth> <{ON}Month#1> .'
               for i in range(1, days + 1)]
    members += [
        f'<{ON}Month#1> <{QB4O}memberOf> <{CP}month> ; <{CA}monthName> "20-Jan" ; <{CA}monthID> "1" ; <{CA}inYear> <{ON}Year#1> .',
        f'<{ON}Year#1> <{QB4O}memberOf> <{CP}year> ; <{CA}yearName> "2020" ; <{CA}yearID> "1" .',
        f'<{ON}Country#11> <{QB4O}memberOf> <{CP}country> ; <{CA}countryName> "Germany" .',
        f'<{ON}Country#13> <{QB4O}memberOf> <{CP}country> ; <{CA}countryName> "Italy" .',
        f'<{ON}ADM1#5> <{QB4O}memberOf> <{CP}adm1> ; <{CA}adm1Name> "Bavaria" ; <{CA}adm1ID> "5" ; <{CA}inCountry> <{ON}Country#11> .',
        f'<{ON}ADM1#7> <{QB4O}memberOf> <{CP}adm1> ; <{CA}adm1Name> "Lazio" ; <{CA}adm1ID> "7" ; <{CA}inCountry> <{ON}Country#13> .',
        f'<{ON}ADM2#70> <{QB4O}memberOf> <{CP}adm2> ; <{CA}adm2Name> "Roma" ; <{CA}adm2ID> "70" ; <{CA}inAdm1> <{ON}ADM1#7> .',
        f'<{ON}HesitancyScore#1> <{QB4O}memberOf> <{CP}hesitancyScore> ; <{CA}hesitancyScoreName> "Low" ; <{CA}hesitancyScoreID> "1" .',
        f'<{ON}HesitancyScore#2> <{QB4O}memberOf> <{CP}hesitancyScore> ; <{CA}hesitancyScoreName> "High" ; <{CA}hesitancyScoreID> "2" .',
    ]
    for n, (pol, name) in enumerate((("PM2.5", "PM2.5"), ("NO2", "NO2")), 1):
        members.append(f'<{ON}Pollutant#{n}> <{QB4O}memberOf> <{CP}pollutant> ; <{CA}pollutantName> "{name}" ; <{CA}pollutantID> "{n}" .')
        for k, band in enumerate(("Good", "Bad")):
            pid = 2 * (n - 1) + k + 1
            members.append(f'<{ON}Pollution#{pid}> <{QB4O}memberOf> <{CP}pollution> ; <{CA}pollutionName> "{band} {pol}" ; '
                           f'<{CA}pollutionID> "{pid}" ; <{CA}ofPollutant> <{ON}Pollutant#{n}> .')
    for k, (t, subs) in enumerate((("Healthcare", ["Inpatient"]), ("Homelike", ["Nursing home"]), ("Other", [])), 1):
        members.append(f'<{ON}DeathPlaceType#{k}> <{QB4O}memberOf> <{CP}deathPlaceType> ; <{CA}deathPlaceTypeName> "{t}" ; <{CA}deathPlaceTypeID> "{k}" .')
        for sub in subs:
            members.append(f'<{ON}DeathPlaceSubtype#{k}> <{QB4O}memberOf> <{CP}deathPlaceSubtype> ; <{CA}deathPlaceSubtypeName> "{sub}" ; '
                           f'<{CA}deathPlaceSubtypeID> "{k}" ; <{CA}inDeathPlaceType> <{ON}DeathPlaceType#{k}> .')
    ds = "<http://purl.org/linked-data/cube#dataSet> <http://bike-csecu.com/datasets/covid/cdw/data#{}>"
    st, vh, ap, total = list(members), list(members), list(members), 0
    pd_ = list(members)
    for n, (prop, idx, deaths) in enumerate((("deathPlaceSubtype", 1, 30), ("deathPlaceSubtype", 2, 12), ("deathPlaceType", 3, 5))):
        cls = "DeathPlaceSubtype" if prop == "deathPlaceSubtype" else "DeathPlaceType"
        pd_.append(f'<urn:o:pd{n}> {ds.format("placeOfDeathDataset")} ; <{CP}Confirmed> "" ; <{CP}Deaths> "{deaths}" ; '
                   f'<{CP}adm1> <{ON}ADM1#5> ; <{CP}month> <{ON}Month#1> ; <{CP}{prop}> <{ON}{cls}#{idx}> .')
    # a row with NO place class at all (only an empty placeholder), as 436 US counties have no urbanicity class
    pd_.append(f'<urn:o:pd_none> {ds.format("placeOfDeathDataset")} ; <{CP}Confirmed> "" ; <{CP}Deaths> "4" ; '
               f'<{CP}adm1> <{ON}ADM1#5> ; <{CP}month> <{ON}Month#1> ; <{CP}deathPlaceType> <{ON}DeathPlaceType#> .')
    for i in range(1, days + 1):
        total += 2 * daily(i)
        # traps: day 2 also carries the occupation data's value for Bavaria that day (5; neither 5 nor the true 7 occurs
        # in another data set that day), as Kosice's records do
        extra = f', "{ENGINEER_CASES[2]}"' if traps and i == 2 else ""
        st.append(f'<urn:o:de{i}> {ds.format("spatioTemporalDataset")} ; <{CP}Confirmed> "{daily(i)}"{extra} ; <{CP}Deaths> "" ; '
                  f'<{CP}adm1> <{ON}ADM1#5> ; <{CP}adm2> <{ON}ADM2#> ; <{CP}day> <{ON}Day#{i}> .')
        shown = 99_999 if i == spike_day else total          # a garbled day, as in the US county data
        st.append(f'<urn:o:it{i}> {ds.format("spatioTemporalDataset")} ; <{CP}Confirmed> "{shown}" ; <{CP}Deaths> "{i // 2}" ; '
                  f'<{CP}adm1> <{ON}ADM1#> ; <{CP}adm2> <{ON}ADM2#70> ; <{CP}day> <{ON}Day#{i}> .')
        for pol, band, base in (("pm", pm25_band(i), 1), ("no2", no2_band(i), 3)):
            pid = base + (band == "Bad")
            # a data set copying the core counts copies the trap too (the real weather copy has the same 134 records)
            ap.append(f'<urn:o:ap{i}_{pol}> {ds.format("airPollutionDataset")} ; <{CP}Confirmed> "{daily(i)}"{extra} ; '
                      f'<{CP}Deaths> "" ; <{CP}adm1> <{ON}ADM1#5> ; <{CP}day> <{ON}Day#{i}> ; <{CP}pollution> <{ON}Pollution#{pid}> .')
        for n, band in ((1, "Low"), (2, "High")):
            vh.append(f'<urn:o:vh{i}_{n}> {ds.format("vaccineHesitancyDataset")} ; <{CP}Confirmed> "{hesitancy(i, band)}" ; '
                      f'<{CP}Deaths> "" ; <{CP}adm1> <{ON}ADM1#5> ; <{CP}day> <{ON}Day#{i}> ; '
                      f'<{CP}hesitancyScore> <{ON}HesitancyScore#{n}> .')
    (d / "spatioTemporalDataset" / "spatioTemporalFact_tabox.ttl").write_text("\n".join(st) + "\n", encoding="utf-8")
    (d / "vaccineHesitancyDataset" / "vaccineHesitancyFact_tabox.ttl").write_text("\n".join(vh) + "\n", encoding="utf-8")
    (d / "placeOfDeathDataset" / "deathPlaceFact_tabox.ttl").write_text("\n".join(pd_) + "\n", encoding="utf-8")
    (d / "airPollutionDataset" / "airPollutionFact_tabox.ttl").write_text("\n".join(ap) + "\n", encoding="utf-8")
    co = list(members)
    for k, (name, values) in enumerate(COMORBIDITY.items(), 1):
        co.append(f'<{ON}DiseaseSubtype#{k}> <{QB4O}memberOf> <{CP}diseaseSubtype> ; <{CA}diseaseSubtypeName> "{name}" ; '
                  f'<{CA}diseaseSubtypeID> "{k}" .')
        co.append(f'<urn:o:co{k}> {ds.format("comorbidityDataset")} ; <{CP}Confirmed> "" ; '
                  f'<{CP}Deaths> {", ".join(chr(34) + v + chr(34) for v in values)} ; '
                  f'<{CP}adm1> <{ON}ADM1#5> ; <{CP}month> <{ON}Month#1> ; <{CP}diseaseSubtype> <{ON}DiseaseSubtype#{k}> .')
    (d / "comorbidityDataset" / "comorbidityFact_tabox.ttl").write_text("\n".join(co) + "\n", encoding="utf-8")
    _weather_and_occupation(d, members, days, ds)
    return d


def thermal(i: int) -> str:
    """Roma's daily temperature band in the synthetic weather cuboid: it CHANGES from day to day."""
    return "Warm" if i % 2 else "Cool"


ENGINEER_CASES = {1: 3, 2: 5, 3: 2}           # Bavaria, "Civil Engineers", days 1-3 (occupation cuboid)
ENGINEER_YEARLY_DEATHS = 7                    # Lazio, "Civil Engineers", dated by YEAR only (like the US rows)
BAVARIA_WEATHER_CASES = 1                     # weather rows for Bavaria on days 1-3 (Warm, Cool, Warm)


def _weather_and_occupation(d: Path, members: list, days: int, ds: str) -> None:
    """weather: Italy (Roma) as a RUNNING TOTAL with a daily-changing temperature band.
    occupation: every row carries an individual, a minor and a major occupation (overlapping levels);
    one row is dated only by year, with an empty day member, as the US occupation deaths are."""
    (d / "weatherDataset").mkdir()
    (d / "occupationDataset").mkdir()
    m = list(members) + [
        f'<{ON}ThermalSubtype#1> <{QB4O}memberOf> <{CP}thermalSubtype> ; <{CA}thermalSubtypeName> "Warm" ; <{CA}thermalSubtypeID> "1" .',
        f'<{ON}ThermalSubtype#2> <{QB4O}memberOf> <{CP}thermalSubtype> ; <{CA}thermalSubtypeName> "Cool" ; <{CA}thermalSubtypeID> "2" .',
        f'<{ON}MajorOcc#1> <{QB4O}memberOf> <{CP}majorOccupation> ; <{CA}majorOccupationName> "Professionals" ; <{CA}majorOccupationID> "1" .',
        f'<{ON}SubmajorOcc#1> <{QB4O}memberOf> <{CP}submajorOccupation> ; <{CA}submajorOccupationName> "Science and Engineering Professionals" ; '
        f'<{CA}submajorOccupationID> "1" ; <{CA}inMajorOcc> <{ON}MajorOcc#1> .',
        f'<{ON}MinorOcc#1> <{QB4O}memberOf> <{CP}minorOccupation> ; <{CA}minorOccupationName> "Engineering Professionals" ; '
        f'<{CA}minorOccupationID> "1" ; <{CA}inSubmajorOcc> <{ON}SubmajorOcc#1> .',
        f'<{ON}IndOcc#1> <{QB4O}memberOf> <{CP}individualOccupation> ; <{CA}individualOccupationName> "Civil Engineers" ; '
        f'<{CA}individualOccupationID> "1" ; <{CA}inMinorOcc> <{ON}MinorOcc#1> .',
    ]
    w, oc, total = list(m), list(m), 0
    for i in range(1, days + 1):
        total += 2 * daily(i)
        w.append(f'<urn:o:w{i}> {ds.format("weatherDataset")} ; <{CP}Confirmed> "{total}" ; <{CP}Deaths> "" ; '
                 f'<{CP}adm1> <{ON}ADM1#> ; <{CP}adm2> <{ON}ADM2#70> ; <{CP}day> <{ON}Day#{i}> ; '
                 f'<{CP}thermalSubtype> <{ON}ThermalSubtype#{1 if thermal(i) == "Warm" else 2}> .')
    for i in ENGINEER_CASES:                    # Bavaria's weather on the engineer days (state level, per day)
        w.append(f'<urn:o:wb{i}> {ds.format("weatherDataset")} ; <{CP}Confirmed> "{BAVARIA_WEATHER_CASES}" ; <{CP}Deaths> "" ; '
                 f'<{CP}adm1> <{ON}ADM1#5> ; <{CP}adm2> <{ON}ADM2#> ; <{CP}day> <{ON}Day#{i}> ; '
                 f'<{CP}thermalSubtype> <{ON}ThermalSubtype#{1 if thermal(i) == "Warm" else 2}> .')
    occ = f'<{CP}individualOccupation> <{ON}IndOcc#1> ; <{CP}minorOccupation> <{ON}MinorOcc#1> ; <{CP}majorOccupation> <{ON}MajorOcc#1>'
    for i, c in ENGINEER_CASES.items():
        oc.append(f'<urn:o:oc{i}> {ds.format("occupationDataset")} ; <{CP}Confirmed> "{c}" ; <{CP}Deaths> "" ; '
                  f'<{CP}adm1> <{ON}ADM1#5> ; <{CP}day> <{ON}Day#{i}> ; <{CP}year> <{ON}Year#1> ; {occ} .')
    oc.append(f'<urn:o:ocy> {ds.format("occupationDataset")} ; <{CP}Confirmed> "" ; <{CP}Deaths> "{ENGINEER_YEARLY_DEATHS}" ; '
              f'<{CP}adm1> <{ON}ADM1#7> ; <{CP}day> <{ON}Day#> ; <{CP}year> <{ON}Year#1> ; {occ} .')
    (d / "weatherDataset" / "weatherFact_tabox.ttl").write_text("\n".join(w) + "\n", encoding="utf-8")
    (d / "occupationDataset" / "occupationFact_tabox.ttl").write_text("\n".join(oc) + "\n", encoding="utf-8")


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    """(store, load stats) of the synthetic cube; built once per test session."""
    from mirror import load
    from store import Store
    from store.local import LocalEngine
    root = tmp_path_factory.mktemp("synthetic")
    stats = load.load(synthetic_dumps(root), root / "mirror", quiet=True)
    return Store(LocalEngine(root / "mirror")), stats


@pytest.fixture(scope="session")
def audited(tmp_path_factory):
    """(store, catalog) of a synthetic cube WITH the data traps, after the data-quality audit (mirror/audit.py):
    a contaminated core record (Bavaria, day 1), a garbled running-total day (Roma, day SPIKE_DAY)."""
    import pyoxigraph as ox
    from backend import overlap, schema_sync as ss
    from backend.catalog import Catalog
    from mirror import audit, load
    from store import Store
    from store.local import LocalEngine
    root = tmp_path_factory.mktemp("audited")
    stats = load.load(synthetic_dumps(root, spike_day=SPIKE_DAY, traps=True), root / "mirror", quiet=True)
    s0 = Store(LocalEngine(root / "mirror"))
    data, index = ss.sync(s0, stats, log=lambda *a: None)
    s0.engine.store = None
    del s0
    w = ox.Store.read_only(str(root / "mirror"))
    report, triples = audit.audit(w, data, index["members"])
    del w
    audit.write_quality_graph(triples, root / "mirror")
    assert (root / "mirror" / "quality_stamp.txt").exists()
    data["data_quality"] = report
    cat = Catalog(data, index["members"])
    store = Store(LocalEngine(root / "mirror"))
    report["overlap"] = overlap.detect(cat, store, log=lambda *a: None)
    return store, cat


SPIKE_DAY = 6


@pytest.fixture(scope="session")
def synthetic_catalog(synthetic):
    from backend import schema_sync as ss
    from backend.catalog import Catalog
    store, stats = synthetic
    data, index = ss.sync(store, stats, log=lambda *a: None)
    return Catalog(data, index["members"])
