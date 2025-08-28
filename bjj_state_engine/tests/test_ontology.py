from __future__ import annotations

from bjj.ontology import ENUMS, idx, one_hot, multi_hot, VERSION


def test_enums_load_and_bijection():
    assert "Members" in ENUMS
    members = ENUMS["Members"].labels
    for i, label in enumerate(members):
        assert ENUMS["Members"].to_index(label) == i
        assert one_hot("Members", label)[i] == 1.0


def test_helpers_multi_hot():
    vec = multi_hot("Interlocks", ["TWO_ON_ONE", "UNDERHOOK"])
    assert vec.sum() == 2


def test_version_string():
    assert VERSION == "1.0.0"
