"""The data-quality rules (mirror/audit.py), on hand-made cases shaped like the real CovKG findings."""
from mirror.audit import classify_multi, clean_running_total, resolve_contaminated


# R1 several values in one record -------------------------------------------------------------------------
def test_a_total_stored_with_its_parts_is_recognised():
    # Texas, influenza and pneumonia, Jan 2021: nine age groups and the all-ages total 5962
    texas = [11, 882, 0, 1254, 127, 1626, 1652, 356, 54, 5962]
    suppressed = [18, 20, 74, 10, 17]          # parts incomplete (cells of 1-9 suppressed), total still the largest
    assert classify_multi([texas, suppressed]) == "max_is_total"


def test_values_that_are_not_a_total_are_not_read_as_one():
    assert classify_multi([[3, 57], [19, 3]]) == "other"          # Kosice: two unrelated values
    assert classify_multi([[1, 29, 6], [0, 2, 3]]) == "other"     # Turkey: max >= rest, but never a total
    assert classify_multi([]) == "single"


def test_contaminating_values_are_dropped_and_ambiguity_quarantines():
    assert resolve_contaminated(["3", "57"], {"57"}) == (["57"], "3")
    drop, kept = resolve_contaminated(["0", "1"], {"0", "1"})       # every value also in the other data set
    assert kept is None and drop == ["0", "1"]
    drop, kept = resolve_contaminated(["1", "29", "6"], {"29"})    # two left: cannot tell which is true
    assert kept is None


# R3 running totals that fall -----------------------------------------------------------------------------
def test_a_garbled_start_is_quarantined():
    # every US county: 78 days of values from a later period, then a restart near zero
    series = [193_576, 214_420, 1_201_264, 425, 900, 1_343, 3_324]
    assert clean_running_total(series) == [True, True, True, False, False, False, False]


def test_a_short_dip_that_recovers_quarantines_the_dip_only():
    series = [100, 120, 0, 0, 130, 140]                             # two days reported as 0, then back
    assert clean_running_total(series) == [False, False, True, True, False, False]


def test_a_lasting_revision_quarantines_the_values_above_the_new_level():
    series = [100, 110, 120, 105, 106, 107, 108, 109, 110, 111, 112]   # 120 revised down, never regained soon
    bad = clean_running_total(series, glitch_days=3)
    assert bad == [False, True, True] + [False] * 8                 # 110 > 105 must go too
    kept = [v for v, b in zip(series, bad) if not b]
    assert kept == sorted(kept)                                     # what is left never falls


def test_a_clean_series_is_untouched():
    assert not any(clean_running_total([1, 2, 2, 5, 9]))


# R2 a series that only repeats another data set ------------------------------------------------------------
def test_a_copied_series_is_recognised(tmp_path):
    """Unit check of the R2 decision on hand-made frames (Turkey: 'core' cases equal its occupation records)."""
    import pandas as pd
    from mirror import audit
    mine = pd.DataFrame({"o": ["a", "b", "c"], "r": ["X", "X", "X"], "dn": ["d1", "d2", "d3"], "v": ["0", "5", "7"]})
    theirs = pd.DataFrame({"o": list("pqrs"), "r": ["X"] * 4, "dn": ["d1", "d2", "d2", "d3"], "v": ["0", "2", "3", "7"]})
    cat = {"cuboids": {"core": {"coverage": {"Confirmed": {"Turkey": {}}}, "value_layout": {"layout": "single"}},
                       "occ": {"coverage": {"Confirmed": {"Turkey": {}}}, "value_layout": {"layout": "split"}}}}
    audit._SERIES.clear()
    audit._SERIES[("core", "m", "Turkey")] = mine
    audit._SERIES[("occ", "m", "Turkey")] = theirs
    report = {"derived": {}}
    audit._derived(None, cat, "core", "Confirmed", "m", ["core", "occ"], report)
    assert report["derived"]["core"]["Confirmed"]["Turkey"]["source"] == "occ"     # d2: 5 = 2 + 3
    report = {"derived": {}}
    audit._SERIES[("core", "m", "Turkey")] = mine.assign(v=["40", "50", "70"])          # a real, independent series
    audit._derived(None, cat, "core", "Confirmed", "m", ["core", "occ"], report)
    assert report["derived"] == {}
