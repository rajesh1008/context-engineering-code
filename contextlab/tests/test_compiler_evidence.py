from datetime import date, datetime

from contextlab.compiler import EvidenceRow, Program, admit_as_of, lower_evidence, packet_fingerprint


def _rows():
    return [EvidenceRow("F", "1", "form", "form text", date(2020, 1, 1), None, datetime(2019, 12, 1)),
            EvidenceRow("B", "1", "bulletin", "old", date(2021, 1, 1), None, datetime(2020, 12, 1),
                        recorded_to=datetime(2021, 6, 1)),
            EvidenceRow("B", "1", "bulletin", "old", date(2021, 1, 1), date(2021, 3, 1), datetime(2021, 6, 1)),
            EvidenceRow("B", "2", "bulletin", "new", date(2021, 3, 1), None, datetime(2021, 6, 1))]


def test_two_clocks_are_independent():
    prog = Program("e", lower_evidence(_rows()))
    then = admit_as_of(prog, valid_at=date(2021, 4, 1), known_at=datetime(2021, 5, 1))
    now = admit_as_of(prog, valid_at=date(2021, 4, 1), known_at=datetime(2022, 1, 1))
    assert [n.attr("version") for n in then.by_kind("evidence") if n.attr("record") == "B"] == ["1"]
    assert [n.attr("version") for n in now.by_kind("evidence") if n.attr("record") == "B"] == ["2"]
    assert packet_fingerprint(then) != packet_fingerprint(now)


def test_every_exclusion_has_a_diagnostic():
    prog = Program("e", lower_evidence(_rows()))
    out = admit_as_of(prog, valid_at=date(2021, 4, 1), known_at=datetime(2022, 1, 1))
    excluded = len(prog.nodes) - len(out.nodes)
    assert excluded == len(out.diagnostics) == 2
    assert out.passes[-1].startswith("admit_as_of(")


def test_lowering_keeps_types():
    for n in lower_evidence(_rows()):
        assert n.kind == "evidence" and n.tier == 2
