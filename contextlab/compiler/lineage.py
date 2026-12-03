"""Decision lineage and policy exceptions (Chapter 8).

A determination is a decision made from a compiled packet. Its lineage record says
which compiled inputs it depended on (rule nodes with their content fingerprints, the
evidence it cited), what the rule selected, what the decision cited, who approved it
and under which policy exception, if any. Records are appended to a hash chain, so an
edit to any past record is detectable.

The point of keeping lineage is the question a rule change asks: which past decisions
depended on the old rule, and which of those would come out differently under the new
one? Without lineage, the only honest answer is to re-review every decision on the
topic. With it, the answer is a query:

  depended   the record lists the old rule's fingerprint among its inputs
  changed    the new rule selects a different document for that claim
  followed   the decision cited what the old rule selected, with no exception
  reopen     depended and changed and followed

Exceptions are first-class records with an approver, a scope, a reason and an expiry.
Recording a decision under an exception without an approver is refused
(E-EXCEPTION-UNAPPROVED); one decided after the expiry, or outside the scope, is
recorded with a warning (W-EXCEPTION-EXPIRED, W-EXCEPTION-SCOPE).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime

from .ir import CompileError, Diagnostic, Node


def rule_fingerprint(rule) -> str:
    """Content identity of a Rulebook rule: statement, table rows and default."""
    return hashlib.sha256(json.dumps(rule.as_dict(), sort_keys=True).encode()).hexdigest()[:12]


def lower_rulebook(book) -> tuple[Node, ...]:
    """One tier-0 rule node per Rulebook rule. The node carries the rule's fingerprint and
    topic, so a packet built from it records exactly which version of which rule it held."""
    return tuple(Node(f"rulebook:{r.rule_id}", "rule", 0, book.line(r), topics=(r.topic,),
                      source=f"rulebook {book.version} ({book.fingerprint()})",
                      attrs=(("owner", r.expert), ("rule_fp", rule_fingerprint(r)), ("rule_id", r.rule_id)))
                 for r in book.rules)


@dataclass(frozen=True)
class PolicyException:
    exception_id: str
    rule_id: str
    selects: str              # the document the exception directs the decision to cite
    scope: tuple[str, ...]    # determination ids it covers
    reason: str
    approved_by: str          # empty means not approved
    approved_at: datetime | None
    expires: datetime | None


@dataclass(frozen=True)
class DecisionRecord:
    decision_id: str
    determination_id: str
    decided_at: datetime
    packet_fp: str                      # fingerprint of the rendered packet the model read
    inputs: tuple[tuple[str, str], ...]  # (node id, content fingerprint) of each compiled input
    rule_id: str | None                 # the rule loaded for the claim's topic, if any
    rule_fp: str | None
    rule_selected: str | None           # the document the rule selected for this claim
    cited: str                          # the document the decision cited
    approved_by: str
    exception_id: str | None = None

    def canonical(self) -> str:
        d = asdict(self)
        d["decided_at"] = self.decided_at.isoformat()
        return json.dumps(d, sort_keys=True)


@dataclass
class LineageLog:
    exceptions: dict = field(default_factory=dict)
    records: list = field(default_factory=list)
    hashes: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)

    GENESIS = "0" * 12

    def add_exception(self, exc: PolicyException) -> None:
        if not exc.approved_by or exc.approved_at is None:
            raise CompileError([Diagnostic("E-EXCEPTION-UNAPPROVED", "error", exc.exception_id,
                                           f"{exc.exception_id}: exception to {exc.rule_id} has no approver; refusing")])
        self.exceptions[exc.exception_id] = exc

    def record(self, rec: DecisionRecord) -> str:
        if rec.exception_id is not None:
            exc = self.exceptions.get(rec.exception_id)
            if exc is None:
                raise CompileError([Diagnostic("E-EXCEPTION-UNAPPROVED", "error", rec.decision_id,
                                               f"{rec.decision_id}: cites exception {rec.exception_id}, "
                                               "which has no approved record; refusing")])
            if exc.expires is not None and rec.decided_at >= exc.expires:
                self.diagnostics.append(Diagnostic("W-EXCEPTION-EXPIRED", "warning", rec.decision_id,
                                                   f"{rec.decision_id}: decided {rec.decided_at:%Y-%m-%d %H:%M} "
                                                   f"under {exc.exception_id}, which expired {exc.expires:%Y-%m-%d %H:%M}"))
            if rec.determination_id not in exc.scope:
                self.diagnostics.append(Diagnostic("W-EXCEPTION-SCOPE", "warning", rec.decision_id,
                                                   f"{rec.decision_id}: {rec.determination_id} is outside the scope "
                                                   f"of {exc.exception_id}"))
        prev = self.hashes[-1] if self.hashes else self.GENESIS
        h = hashlib.sha256((prev + rec.canonical()).encode()).hexdigest()[:12]
        self.records.append(rec)
        self.hashes.append(h)
        return h

    def verify(self) -> int | None:
        """Recompute the chain; return the index of the first record that no longer matches."""
        prev = self.GENESIS
        for i, (rec, h) in enumerate(zip(self.records, self.hashes)):
            prev = hashlib.sha256((prev + rec.canonical()).encode()).hexdigest()[:12]
            if prev != h:
                return i
        return None

    def depending_on(self, rule_fp: str) -> list[DecisionRecord]:
        return [r for r in self.records if r.rule_fp == rule_fp]

    def explain(self, decision_id: str) -> list[str]:
        r = next(x for x in self.records if x.decision_id == decision_id)
        out = [f"{r.decision_id} {r.determination_id} decided {r.decided_at:%Y-%m-%d %H:%M}, approved by {r.approved_by}",
               f"  packet {r.packet_fp}; inputs {len(r.inputs)}"]
        if r.rule_id:
            out.append(f"  rule {r.rule_id} ({r.rule_fp}) selected {r.rule_selected}")
        if r.exception_id:
            e = self.exceptions[r.exception_id]
            out.append(f"  exception {e.exception_id} to {e.rule_id}, approved by {e.approved_by} "
                       f"{e.approved_at:%Y-%m-%d}: selects {e.selects}")
        out.append(f"  cited {r.cited}")
        return out


@dataclass(frozen=True)
class Impact:
    record: DecisionRecord
    now_selects: str
    changed: bool
    followed: bool

    @property
    def reopen(self) -> bool:
        return self.changed and self.followed


def impact(log: LineageLog, old_rule, new_rule, claim_of) -> list[Impact]:
    """For every logged decision that depended on old_rule (by fingerprint), what new_rule
    selects for the same claim, whether that differs, and whether the decision followed the
    old rule. claim_of(determination_id) returns the claim the rule resolves against."""
    fp = rule_fingerprint(old_rule)
    out = []
    for r in log.depending_on(fp):
        now = new_rule.resolve(claim_of(r.determination_id))
        followed = r.exception_id is None and r.cited == r.rule_selected
        out.append(Impact(r, now, now != r.rule_selected, followed))
    return out


def what_if(log: LineageLog, rule_id: str, new_rule, claim_of) -> list[tuple[DecisionRecord, str]]:
    """Before a release: logged decisions on any version of rule_id whose rule selection the
    proposed rule would change. Exposure, not a verdict: each one is a claim to probe."""
    return [(r, s) for r in log.records if r.rule_id == rule_id
            if (s := new_rule.resolve(claim_of(r.determination_id))) != r.rule_selected]
