"""Evidence nodes and bitemporal admission (Chapter 9).

An evidence row carries two clocks. Valid time says when the text governs the world:
valid_from inclusive, valid_to exclusive, the effective dates printed on the document.
Transaction time says when this system held the row: recorded_from inclusive,
recorded_to exclusive, set by the store, never by the document. A correction that is
published late and takes effect early (a retroactive amendment) closes the old row in
transaction time and adds new rows; nothing is overwritten.

admit_as_of(valid_at, known_at) answers the question an audit asks: what would this
system have admitted for a loss on valid_at, using only what it had recorded by
known_at? With known_at set to the decision time it reproduces the packet the adjuster
saw; with known_at set to now it gives today's answer for the same loss.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, datetime

from .ir import CompileError, Diagnostic, Node, Program


@dataclass(frozen=True)
class EvidenceRow:
    record_id: str
    version: str
    kind: str                         # form | endorsement | bulletin | ...
    text: str
    valid_from: date | None
    valid_to: date | None             # exclusive; None while in force
    recorded_from: datetime
    recorded_to: datetime | None = None   # exclusive; None while current in the store
    version_origin: str = "document"  # where the version came from: document | file-mtime | ...
    jurisdiction: str = "ALL"

    def in_force(self, on: date) -> bool:
        return (self.valid_from is None or on >= self.valid_from) and (self.valid_to is None or on < self.valid_to)

    def held_at(self, t: datetime) -> bool:
        return t >= self.recorded_from and (self.recorded_to is None or t < self.recorded_to)


def _iso(x) -> str:
    return "" if x is None else x.isoformat()


def lower_evidence(rows) -> tuple[Node, ...]:
    """One tier-2 node per bitemporal row; the node id names the row, not just the record."""
    return tuple(Node(f"evidence:{r.record_id}({r.version})@{r.recorded_from:%Y-%m-%dT%H:%M}", "evidence", 2, r.text,
                      source=f"{r.record_id} ({r.version})",
                      attrs=tuple(sorted({"record": r.record_id, "version": r.version, "doc_kind": r.kind,
                                          "valid_from": _iso(r.valid_from), "valid_to": _iso(r.valid_to),
                                          "recorded_from": _iso(r.recorded_from),
                                          "recorded_to": _iso(r.recorded_to),
                                          "origin": r.version_origin, "jurisdiction": r.jurisdiction}.items())))
                 for r in rows)


def _row(n: Node) -> EvidenceRow:
    a = dict(n.attrs)
    d = lambda s: date.fromisoformat(s) if s else None          # noqa: E731
    t = lambda s: datetime.fromisoformat(s) if s else None      # noqa: E731
    return EvidenceRow(a["record"], a["version"], a["doc_kind"], n.text, d(a["valid_from"]), d(a["valid_to"]),
                       t(a["recorded_from"]), t(a["recorded_to"]), a["origin"], a["jurisdiction"])


def admit_as_of(prog: Program, *, valid_at: date, known_at: datetime, jurisdiction: str | None = None,
                require_origin: str = "document") -> Program:
    """Keep the evidence rows the store held at known_at that were in force on valid_at.
    Every row left out gets a diagnostic naming the clock that excluded it. Two admitted
    rows for one record means the store contradicts itself at that instant: refuse."""
    keep, diags = [], []
    for n in prog.nodes:
        if n.kind != "evidence":
            keep.append(n)
            continue
        r = _row(n)
        if r.recorded_from > known_at:
            diags.append(Diagnostic("I-NOT-YET-RECORDED", "info", n.node_id,
                                    f"{n.source}: recorded {r.recorded_from:%Y-%m-%d %H:%M}, after {known_at:%Y-%m-%d %H:%M}"))
        elif not r.held_at(known_at):
            diags.append(Diagnostic("I-ROW-CLOSED", "info", n.node_id,
                                    f"{n.source}: row closed in the store at {r.recorded_to:%Y-%m-%d %H:%M}"))
        elif jurisdiction and r.jurisdiction not in ("ALL", jurisdiction):
            diags.append(Diagnostic("I-JURISDICTION", "info", n.node_id, f"{n.source}: {r.jurisdiction} only"))
        elif r.version_origin != require_origin:
            diags.append(Diagnostic("W-VERSION-ORIGIN", "warning", n.node_id,
                                    f"{n.source}: version came from {r.version_origin}, {require_origin} required; "
                                    f"withheld and quarantined"))
        elif not r.in_force(valid_at):
            diags.append(Diagnostic("W-NOT-IN-FORCE", "warning", n.node_id,
                                    f"{n.source}: in force {_iso(r.valid_from)} to {_iso(r.valid_to) or 'open'}, "
                                    f"not on {valid_at.isoformat()}"))
        else:
            keep.append(n)
    seen: dict[str, str] = {}
    clash = []
    for n in keep:
        if n.kind == "evidence":
            rec = n.attr("record")
            if rec in seen:
                clash.append(Diagnostic("E-AMBIGUOUS-ROW", "error", n.node_id,
                                        f"{rec}: two rows held at {known_at:%Y-%m-%d %H:%M} and in force on "
                                        f"{valid_at.isoformat()} ({seen[rec]}, {n.node_id}); refusing"))
            seen[rec] = n.node_id
    if clash:
        raise CompileError(clash)
    return prog.with_(nodes=keep, diagnostics=diags,
                      pass_name=f"admit_as_of(valid={valid_at.isoformat()}, known={known_at:%Y-%m-%dT%H:%M})")


PRECEDENCE = ("bulletin", "endorsement", "form")    # Chapter 7: bulletin, then endorsement, then form


def governing(prog: Program) -> Node | None:
    ev = prog.by_kind("evidence")
    for k in PRECEDENCE:
        for n in ev:
            if n.attr("doc_kind") == k:
                return n
    return None


def render_evidence(prog: Program) -> str:
    lines = []
    for i, n in enumerate(prog.by_kind("evidence"), 1):
        lines.append(f"[S{i}] {n.source} | {n.attr('doc_kind')} | in force {n.attr('valid_from')} to "
                     f"{n.attr('valid_to') or 'open'}\n{n.text}")
    return "\n".join(lines)


def packet_fingerprint(prog: Program) -> str:
    return hashlib.sha256(render_evidence(prog).encode()).hexdigest()[:12]
