"""Chapter 9, bitemporal admission: the as-of replay reproduces the logged packet,
the reopen list is exactly the determinations decided before the correction with losses
inside the retroactive window, and a valid-time-only table cannot reproduce the packet."""
from datetime import date, datetime

import bitemporal as B
from contextlab.compiler import CompileError, EvidenceRow, governing


def test_as_of_decision_reproduces_logged_packet():
    loss, decided = date(2026, 2, 7), datetime(2026, 2, 10, 12)
    assert governing(B.packet(loss, decided)).source == "IA-ID-2025-11 (2025-11)"
    assert governing(B.packet(loss, B.NOW)).source == "IA-ID-2026-02 (2026-02)"


def test_reopen_list_is_the_retroactive_window():
    flips = [d for d, l, t in B.DECISIONS
             if B.gov(B.packet(date.fromisoformat(l), datetime.fromisoformat(t))) != B.gov(B.packet(date.fromisoformat(l), B.NOW))]
    expected = [d for d, l, t in B.DECISIONS
                if date.fromisoformat(l) >= date(2026, 2, 1) and datetime.fromisoformat(t) < B.CORRECTION]
    assert flips == expected == ["IA-R-03", "IA-R-04", "IA-R-05"]


def test_version_origin_withheld_with_reason():
    p = B.packet(date(2026, 4, 2), B.NOW)
    assert all("LM 112" not in n.source for n in p.by_kind("evidence"))
    assert any(d.code == "W-VERSION-ORIGIN" for d in p.diagnostics)


def test_ambiguous_rows_refused():
    rows = B.ROWS[:2] + [EvidenceRow("IA-ID-2025-11", "x", "bulletin", "dup", date(2025, 12, 1), None,
                                     datetime(2025, 12, 1), jurisdiction="IA")]
    try:
        B.packet(date(2026, 2, 7), datetime(2026, 2, 10, 12), rows)
    except CompileError as e:
        assert e.diagnostics[0].code == "E-AMBIGUOUS-ROW"
    else:
        raise AssertionError("expected CompileError")


def test_lab_output_committed_matches():
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        B.main()
    assert (B.HERE / "bitemporal.txt").read_text() == buf.getvalue()
