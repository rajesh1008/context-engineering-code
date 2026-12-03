"""Chapter 8 lab, part I: decision lineage. Every determination is logged with the rule
version it was compiled with, what the rule selected, what it cited, who signed it off
and any policy exception; a rule change then becomes a query over the log.

The production history is constructed (simulation): sim-large decides each of the 500
reviewed determinations three days after its date of loss; Rulebook r0.9 serves every
decision before 15 January 2026 09:00 and r1.0 every decision after. Tom Brennan
approved one exception to R11 on 8 December 2025, for DET-0326, pending the revision.

    python3 lineage.py      # writes lineage.txt
"""
from __future__ import annotations

import hashlib
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, time, timedelta

from lab import HERE, R09, R10, R11_BOOK
from standin import CORPUS, PipelineConfig, run_set
from contextlab.instructions import V22
from contextlab.compiler import CompileError
from contextlab.compiler.lineage import (DecisionRecord, LineageLog, PolicyException, impact,
                                         lower_rulebook, rule_fingerprint, what_if)

RELEASE_R10 = datetime(2026, 1, 15, 9, 0)
EXC = PolicyException("EXC-R11-01", "R11", "WI-OCI-2024-11", ("DET-0326",),
                      "Wisconsin swerve after 2024-11-01: bulletin treats it as contact; R11 under revision",
                      "Tom Brennan (rule owner)", datetime(2025, 12, 8, 17, 0), RELEASE_R10)
claim = CORPUS.by_id.__getitem__


def decided_at(d) -> datetime:
    return datetime.combine(d.loss + timedelta(days=3), time(10, 0))


def packet_fp(rendered) -> str:
    return hashlib.sha256("\n".join(s.text for s in rendered.segments).encode()).hexdigest()[:12]


def build_log(model: str = "sim-large") -> LineageLog:
    log = LineageLog()
    log.add_exception(EXC)
    nodes = {b.version: {n.node_id: n for n in lower_rulebook(b)} for b in (R09, R10)}
    for d in sorted(CORPUS.determinations, key=lambda d: (decided_at(d), d.determination_id)):
        at = decided_at(d)
        book = R09 if at < RELEASE_R10 else R10
        t = run_set(PipelineConfig(True, model, V22, book), [d])[0]
        rule = book.rule_for(d.topic)
        inputs = []
        if rule is not None:
            n = nodes[book.version][f"rulebook:{rule.rule_id}"]
            inputs.append((n.node_id, n.attr("rule_fp")))
        inputs += [(s.span.span_id, hashlib.sha256(s.text.encode()).hexdigest()[:12])
                   for s in t.rendered.segments if s.span and s.span.meta.get("kind") == "evidence"]
        exc = EXC.exception_id if d.determination_id in EXC.scope and at < EXC.expires else None
        cited = EXC.selects if exc else t.answer.provision.doc_id
        log.record(DecisionRecord(f"DEC-{d.determination_id[4:]}", d.determination_id, at, packet_fp(t.rendered),
                                  tuple(inputs), rule.rule_id if rule else None,
                                  rule_fingerprint(rule) if rule else None,
                                  rule.resolve(d) if rule else None, cited, "adjuster sign-off", exc))
    return log


def main() -> None:
    out: list[str] = []
    p = out.append
    log = build_log()
    old, new = R09.rule_for("deer_swerve"), R10.rule_for("deer_swerve")
    n09 = sum(r.decided_at < RELEASE_R10 for r in log.records)

    p("A. The decision log (constructed history, sim-large)")
    p(f"  decisions logged: {len(log.records)}; compiled with r0.9: {n09}; with r1.0: {len(log.records) - n09}")
    p(f"  rule fingerprints that differ between r0.9 and r1.0: "
      + ", ".join(f"{a.rule_id} {rule_fingerprint(a)} -> {rule_fingerprint(b)}"
                  for a, b in zip(R09.rules, R10.rules) if rule_fingerprint(a) != rule_fingerprint(b)))
    p(f"  exception {EXC.exception_id} to {EXC.rule_id}: approved by {EXC.approved_by} {EXC.approved_at:%Y-%m-%d %H:%M}, "
      f"scope {', '.join(EXC.scope)}, expires {EXC.expires:%Y-%m-%d %H:%M}")
    p(f"  chain head {log.hashes[-1]}; verify: {'intact' if log.verify() is None else 'BROKEN'}")
    p("")

    p("B. R11 changes in r1.0: which past decisions does that touch?")
    topic = [r for r in log.records if r.rule_id == "R11"]
    imp = impact(log, old, new, claim)
    p(f"  by topic search (every deer-swerve decision): {len(topic)}")
    p(f"  by lineage (decisions compiled with R11 {rule_fingerprint(old)}): {len(imp)}")
    p(f"  of those, the new rule selects a different document: {sum(i.changed for i in imp)}")
    p("  decision   claim      state  loss        rule selected  r1.0 selects    cited           exception    reopen")
    for i in imp:
        if i.changed:
            r = i.record
            p(f"  {r.decision_id:<10} {r.determination_id:<10} {claim(r.determination_id).state:<6} "
              f"{claim(r.determination_id).loss}  {r.rule_selected:<14} {i.now_selects:<15} {r.cited:<15} "
              f"{(r.exception_id or '-'):<12} {'yes' if i.reopen else 'no'}")
    reopen = [i.record.determination_id for i in imp if i.reopen]
    p(f"  reopen: {', '.join(reopen)} ({len(reopen)} of {len(topic)} deer-swerve decisions)")
    later = [r for r in topic if r.decided_at >= RELEASE_R10 and r.rule_selected == "WI-OCI-2024-11"]
    p(f"  compiled with r1.0 and bulletin-governed: {', '.join(r.determination_id for r in later)} "
      f"(cited {', '.join(r.cited for r in later)}; not in the lineage query)")
    p("")

    p("C. Explaining two decisions from the log")
    for did in ("DEC-0030", "DEC-0326"):
        out.extend("  " + line for line in log.explain(did))
    p("")

    p("D. Before a release: exposure of the proposed r1.1 R6 (blocked by the gate)")
    ex = what_if(log, "R6", R11_BOOK.rule_for("roof_matching"), claim)
    p(f"  logged R6 decisions: {sum(r.rule_id == 'R6' for r in log.records)}; whose rule selection r1.1 would change: {len(ex)}")
    for r, s in ex:
        p(f"    {r.determination_id} loss {claim(r.determination_id).loss}: {r.rule_selected} -> {s} (cited {r.cited})")
    p("")

    p("E. Exceptions the log refuses or flags")
    scratch = deepcopy(log)
    try:
        scratch.add_exception(replace(EXC, exception_id="EXC-R11-02", approved_by="", approved_at=None))
    except CompileError as e:
        p(f"  CompileError: {e}")
    try:
        scratch.record(replace(log.records[0], decision_id="DEC-X1", exception_id="EXC-R11-09"))
    except CompileError as e:
        p(f"  CompileError: {e}")
    late = next(r for r in log.records if r.determination_id == "DET-0415")
    scratch.record(replace(late, decision_id="DEC-X2", exception_id=EXC.exception_id))
    for dg in scratch.diagnostics:
        p(f"  {dg.code:<20} {dg.message}")
    p("")

    p("F. An edited record breaks the chain")
    tampered = deepcopy(log)
    k = next(i for i, r in enumerate(tampered.records) if r.determination_id == "DET-0030")
    tampered.records[k] = replace(tampered.records[k], cited="WI-OCI-2024-11")
    p(f"  DEC-0030 cited changed to WI-OCI-2024-11 after the fact: first mismatch at record {tampered.verify()} "
      f"of {len(tampered.records)} (DEC-0030 is record {k})")

    text = "\n".join(out) + "\n"
    (HERE / "lineage.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
