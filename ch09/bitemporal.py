"""Chapter 9: two clocks for evidence, and what an audit can reconstruct.

A constructed history, not records from the Lakeshore inventory: an Iowa bulletin on
roof matching, published 20 November 2025 and in force from 1 December 2025, is amended
by a bulletin published on 20 February 2026 that takes effect retroactively from
1 February 2026. Six Iowa roof determinations were decided around the change.

Part A replays one determination twice: as of the decision and as of now. Part B finds every determination whose
answer would change, the reopen list. Part C stores the same history in a valid-time-only
table, which overwrites, and shows that it cannot reproduce what the adjuster saw.
Part D is the Chapter 9 failure injection on the same clocks: a version taken from a
file's modification time.

Deterministic; no model; no API key. Writes bitemporal.txt. Run: python3 bitemporal.py
"""
from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from contextlab.compiler import (CompileError, EvidenceRow, Program, admit_as_of, governing,  # noqa: E402
                                 lower_evidence, packet_fingerprint)

T = lambda s: datetime.fromisoformat(s)     # noqa: E731
D = date.fromisoformat
CORRECTION = T("2026-02-20T09:00")
NOW = T("2026-10-30T09:00")

ROWS = [
    EvidenceRow("HO-3", "2024-06", "form", "Section I Conditions: settle roof losses by the policy as written.",
                D("2024-06-01"), None, T("2024-05-15T09:00"), jurisdiction="ALL"),
    # the November bulletin as first recorded: open-ended validity
    EvidenceRow("IA-ID-2025-11", "2025-11", "bulletin", "Matching: replace undamaged roof surfaces where a "
                "reasonable match is not available.", D("2025-12-01"), None, T("2025-11-20T09:00"),
                recorded_to=CORRECTION, jurisdiction="IA"),
    # the same bulletin re-recorded at the correction: its validity now ends on 1 February
    EvidenceRow("IA-ID-2025-11", "2025-11", "bulletin", "Matching: replace undamaged roof surfaces where a "
                "reasonable match is not available.", D("2025-12-01"), D("2026-02-01"), CORRECTION,
                jurisdiction="IA"),
    # the amendment: published 20 February, effective 1 February
    EvidenceRow("IA-ID-2026-02", "2026-02", "bulletin", "Matching: replace undamaged surfaces on the same roof "
                "plane only; other planes are settled by the policy.", D("2026-02-01"), None, CORRECTION,
                jurisdiction="IA"),
    # Part D: a scan whose version was filled from the file's modification time
    EvidenceRow("LM 112", "2026-03", "endorsement", "Roof surfacing endorsement (scan).", D("2026-03-14"), None,
                T("2026-03-14T16:02"), version_origin="file-mtime", jurisdiction="IA"),
]

DECISIONS = [  # (determination, date of loss, decision time)
    ("IA-R-01", "2025-11-25", "2025-11-28T10:00"),
    ("IA-R-02", "2026-01-20", "2026-01-25T10:00"),
    ("IA-R-03", "2026-02-03", "2026-02-05T10:00"),
    ("IA-R-04", "2026-02-07", "2026-02-10T12:00"),
    ("IA-R-05", "2026-02-15", "2026-02-18T15:00"),
    ("IA-R-06", "2026-02-12", "2026-02-24T11:00"),
]


def packet(valid_at: date, known_at: datetime, rows=ROWS) -> Program:
    return admit_as_of(Program("evidence", lower_evidence(rows)), valid_at=valid_at, known_at=known_at,
                       jurisdiction="IA")


def gov(p: Program) -> str:
    g = governing(p)
    return g.source if g else "none"


def main() -> None:
    out = []
    loss, decided = D("2026-02-07"), T("2026-02-10T12:00")
    out.append("A. IA-R-04, loss 2026-02-07, decided 2026-02-10 12:00: two replays")
    out.append("  question                                   known at           governing                 packet")
    replays = [("what the adjuster saw (as of the decision)", decided),
               ("what the store holds now, same loss", NOW)]
    logged = packet(loss, decided)
    for label, k in replays:
        p = packet(loss, k)
        out.append(f"  {label:<42} {k:%Y-%m-%d %H:%M}   {gov(p):<25} {packet_fingerprint(p)}")
    out.append(f"  packet fingerprint written to the decision log at the decision: {packet_fingerprint(logged)}")
    out.append("  diagnostics, known now:")
    for d in packet(loss, NOW).diagnostics:
        out.append(f"    {d.code:<20} {d.message}")

    out.append("")
    out.append("B. The reopen list: determinations whose governing document differs between")
    out.append("   what was known at the decision and what is known now (same date of loss)")
    out.append("  determination  loss        decided            then                      now                       reopen")
    reopen = 0
    for det, l, t in DECISIONS:
        then, now = gov(packet(D(l), T(t))), gov(packet(D(l), NOW))
        flag = "yes" if then != now else "no"
        reopen += flag == "yes"
        out.append(f"  {det:<14} {l}  {T(t):%Y-%m-%d %H:%M}   {then:<25} {now:<25} {flag}")
    out.append(f"  {reopen} of {len(DECISIONS)} determinations to reopen")

    out.append("")
    out.append("C. The same history in a valid-time-only table (the correction overwrites the row)")
    latest = [r for r in ROWS if r.recorded_to is None]
    vt_only = [EvidenceRow(r.record_id, r.version, r.kind, r.text, r.valid_from, r.valid_to,
                           T("2000-01-01T00:00"), None, r.version_origin, r.jurisdiction) for r in latest]
    p_vt = packet(loss, decided, vt_only)
    out.append(f"  reconstruction of IA-R-04 at its decision time: governing {gov(p_vt)}, packet "
               f"{packet_fingerprint(p_vt)}")
    out.append(f"  logged packet {packet_fingerprint(logged)}: "
               f"{'match' if packet_fingerprint(p_vt) == packet_fingerprint(logged) else 'MISMATCH'}; the table "
               f"credits the adjuster with a bulletin published ten days after the decision")

    out.append("")
    out.append("D. Processing time posing as valid time: LM 112, version from the file's modification time")
    p = packet(D("2026-04-02"), NOW)
    for d in p.diagnostics:
        if "LM 112" in d.message:
            out.append(f"  {d.code:<20} {d.message}")

    out.append("")
    out.append("E. A store that contradicts itself is refused, not resolved")
    broken = ROWS[:2] + [EvidenceRow("IA-ID-2025-11", "2025-11b", "bulletin", "duplicate row", D("2025-12-01"),
                                     None, T("2025-12-01T09:00"), jurisdiction="IA")]
    try:
        packet(loss, decided, broken)
        out.append("  admitted (unexpected)")
    except CompileError as e:
        out.append(f"  CompileError: {e.diagnostics[0].code}: {e.diagnostics[0].message}")

    (HERE / "bitemporal.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
