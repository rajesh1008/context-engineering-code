import math
import pytest
from contextlab.entity import (FellegiSunter, Record, Registry, block, cluster, compare, jaro_winkler,
                               norm_name, norm_phone, pair_metrics, soundex)


def test_normalisers():
    assert norm_name("NORTHWOODS ROOFING & EXTERIORS, LLC") == "northwoods roofing and exteriors"
    assert norm_name("Lakeside Rest. Inc.") == "lakeside restoration"
    assert norm_phone("+1 (218) 555-0142") == "2185550142"
    assert norm_phone("555-0142") is None
    assert soundex("Robert") == soundex("Rupert") == "R163"


def test_jaro_winkler_reference_values():
    assert jaro_winkler("martha", "marhta") == pytest.approx(0.9611, abs=1e-4)
    assert jaro_winkler("dwayne", "duane") == pytest.approx(0.84, abs=1e-2)
    assert jaro_winkler("abc", "abc") == 1.0


def test_compare_levels_and_missing():
    a = Record("1", "x", "Brule Roofing LLC", "2185550142", "55802", "WI-1", "12 Main St")
    b = Record("2", "y", "BRULE ROOFING", "2185550143", None, None, "12 Main Street")
    assert compare(a, b) == ("agree", "partial", "missing", "missing", "agree")
    assert compare(a, b, phone_partial=False)[1] == "disagree"


def test_em_separates_and_weights_are_finite():
    pats = [("agree", "agree", "agree", "missing", "missing")] * 40 + \
           [("partial", "disagree", "disagree", "missing", "missing")] * 160
    fs = FellegiSunter().init().fit_em(pats)
    assert 0.15 < fs.p < 0.25
    assert fs.weight(pats[0]) > 5 > -5 > fs.weight(pats[-1])
    assert all(math.isfinite(w) for d in fs.field_weights().values() for w in d.values())


def test_cannot_link_refuses_two_licences():
    recs = [Record("a", "s", "X", licence="L1"), Record("b", "s", "X"), Record("c", "s", "X", licence="L2")]
    clu, refused = cluster(recs, [("a", "b", 9.0), ("b", "c", 8.0)], cannot_link=True)
    assert len(refused) == 1 and sorted(map(len, clu)) == [1, 2]
    clu2, _ = cluster(recs, [("a", "b", 9.0), ("b", "c", 8.0)], cannot_link=False)
    assert len(clu2) == 1


def test_pair_metrics_and_blocking():
    m = pair_metrics([["a", "b"], ["c"]], {"a": 1, "b": 1, "c": 1})
    assert m["precision"] == 1.0 and m["recall"] == pytest.approx(1 / 3)
    recs = [Record("a", "s", "Brule Roofing", "2185550142"), Record("b", "s", "Brool Roofing", None, "55802"),
            Record("c", "s", "Zenith Plumbing", None, "53703")]
    assert ("a", "b") in block(recs) and ("a", "c") not in block(recs)


def test_registry_history_and_as_of():
    reg = Registry()
    e1 = reg.create(["r1", "r2"], "2026-01-01")
    e2 = reg.create(["r3"], "2026-01-01")
    reg.merge(e1, e2, "2026-02-01", "rename", "owner")
    assert reg.resolve("r3", "2026-01-15") == e2 and reg.resolve("r3", "2026-02-02") == e1
    e3 = reg.split(e1, ["r3"], "2026-03-01", "wrong merge", "analyst")
    assert reg.resolve("r3") == e3 and reg.members(e1) == ["r1", "r2"]
    with pytest.raises(ValueError):
        reg.merge(e1, e3, "2026-03-02", "x", "")
    with pytest.raises(ValueError):
        reg.split(e1, ["r9"], "2026-03-03", "x", "a")
    with pytest.raises(ValueError):
        reg.create(["r4"], "2025-12-01")


def test_registry_refuses_licence_conflict_without_override():
    reg = Registry(licence={"r1": "L1", "r3": "L2"})
    e1 = reg.create(["r1", "r2"], "2026-01-01"); e2 = reg.create(["r3"], "2026-01-01")
    with pytest.raises(ValueError, match="conflicting licences"):
        reg.merge(e1, e2, "2026-02-01", "same name", "op")
    reg.merge(e1, e2, "2026-02-01", "same name", "op", override="licence stale")
    assert "OVERRIDE: licence stale" in reg.events[-1].reason and reg.resolve("r3") == e1
