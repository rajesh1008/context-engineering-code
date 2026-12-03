"""Passes. Each takes a Program and returns a new one with diagnostics appended.

check_types        kinds, tiers, unique ids, dangling annotations
lint_examples      each example cites the document that governs its source (Section 6.4)
resolve_precedence cross-tier clashes settled by tier with a named fallback; same-tier
                   clashes refused (Sections 7.1 and 7.6)
"""
from __future__ import annotations

from .ir import KIND_TIERS, CompileError, Diagnostic, Program


def check_types(prog: Program) -> Program:
    diags, seen = [], set()
    rules = {n.attr("name") for n in prog.by_kind("rule")}
    for n in prog.nodes:
        if n.kind not in KIND_TIERS:
            diags.append(Diagnostic("E-KIND", "error", n.node_id, f"{n.node_id}: unknown kind {n.kind!r}"))
        elif n.tier != KIND_TIERS[n.kind]:
            diags.append(Diagnostic("E-TIER", "error", n.node_id,
                                    f"{n.node_id}: a {n.kind} must be tier {KIND_TIERS[n.kind]}, not {n.tier}"))
        if n.node_id in seen:
            diags.append(Diagnostic("E-DUP", "error", n.node_id, f"{n.node_id}: duplicate node id"))
        seen.add(n.node_id)
        if not n.text.strip():
            diags.append(Diagnostic("E-EMPTY", "error", n.node_id, f"{n.node_id}: empty text"))
        for r in n.negates:
            if r not in rules:
                diags.append(Diagnostic("I-NEGATES-ABSENT", "info", n.node_id,
                                        f"{n.node_id} countermands rule {r}, which this version does not contain"))
    return prog.with_(diagnostics=diags, pass_name="check_types")


def lint_examples(prog: Program, corpus) -> Program:
    diags = []
    for n in prog.by_kind("example"):
        gov = corpus.governing(corpus.by_id[n.attr("det")])
        if gov.doc_id != n.attr("cites"):
            diags.append(Diagnostic("E-EXAMPLE-CITES", "error", n.node_id,
                                    f"example {n.attr('id')}: cites {n.attr('cites')}, but {gov.doc_id} "
                                    f"governs {n.attr('det')}"))
    return prog.with_(diagnostics=diags, pass_name="lint_examples")


def resolve_precedence(prog: Program, fallback: Program | None = None) -> Program:
    """A tier-1 node that countermands a tier-0 rule present in the program loses: it is
    withheld and, if the fallback program holds a clean node with the same id, that node is
    served instead (the policy of Listing 7.11). Two tier-1 skills that share a topic and
    steer towards different document kinds cannot be ordered by tier, so the pass refuses:
    it raises CompileError rather than pick one, and the release is blocked until an owner
    decides."""
    rules = {n.attr("name") for n in prog.by_kind("rule")}
    skills = prog.by_kind("skill")
    same = []
    for i, a in enumerate(skills):
        for b in skills[i + 1:]:
            shared = sorted(set(a.topics) & set(b.topics))
            if shared and a.prefers and b.prefers and a.prefers != b.prefers:
                same.append(Diagnostic("E-SAME-TIER", "error", b.node_id,
                                       f"{a.node_id} (prefers {a.prefers}) and {b.node_id} (prefers {b.prefers}) "
                                       f"clash on {', '.join(shared)} at tier 1; tier cannot decide, refusing"))
    if same:
        raise CompileError(same)
    clean = {n.node_id: n for n in (fallback.nodes if fallback else ()) if not (set(n.negates) & rules)}
    out, diags, changed = [], [], False
    for n in prog.nodes:
        lost = [r for r in n.negates if r in rules] if n.tier > 0 else []
        if not lost:
            out.append(n)
            continue
        changed = True
        repl = clean.get(n.node_id)
        for r in lost:
            action = (f"served {repl.node_id} from {fallback.version}" if repl else "withheld with no fallback")
            diags.append(Diagnostic("W-WITHHELD", "warning", n.node_id,
                                    f"rule {r} (tier 0) beats {n.node_id} (tier {n.tier}): {action} for topics "
                                    f"{', '.join(n.topics)}; owner must rewrite it"))
        if repl is not None:
            out.append(repl)
    return prog.with_(nodes=out, diagnostics=diags, pass_name="resolve_precedence",
                      version=prog.version + "+resolved" if changed else None)
