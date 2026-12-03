"""contextlab.compiler: the context compiler's first slice (instructions tier).

Source (an Instructions object, Chapters 6-7) is lowered to a typed intermediate
representation (ir.Program of ir.Node), checked by passes (types, example lint,
precedence), and rendered for a target. The design rule is the one a compiler
gives a program: every decision about what the model will see is made, recorded
and reproducible before the model is called. Evidence nodes share the IR; evidence.py
holds the bitemporal admission pass (Chapter 9), lineage.py the decision log that
records which compiled rule each determination depended on (Chapter 8), and later
chapters add theirs.
"""
from .ir import Diagnostic, Node, Program, CompileError
from .lower import lower_instructions
from .passes import check_types, lint_examples, resolve_precedence
from .render import render, TARGETS
from .driver import Compiled, compile_instructions
from .evidence import EvidenceRow, admit_as_of, governing, lower_evidence, packet_fingerprint, render_evidence
from .lineage import (DecisionRecord, Impact, LineageLog, PolicyException, impact, lower_rulebook,
                      rule_fingerprint, what_if)

__all__ = ["Diagnostic", "Node", "Program", "CompileError", "lower_instructions", "check_types",
           "lint_examples", "resolve_precedence", "render", "TARGETS", "Compiled", "compile_instructions",
           "EvidenceRow", "lower_evidence", "admit_as_of", "governing", "render_evidence", "packet_fingerprint",
           "DecisionRecord", "Impact", "LineageLog", "PolicyException", "impact", "lower_rulebook",
           "rule_fingerprint", "what_if"]
