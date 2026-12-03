"""Typed IR. A Node is one unit the model may see; a Program is an ordered tuple of them.

Kinds and the tiers they may occupy are fixed here, so a mis-tiered node is a type error
found before rendering rather than a behaviour found in production:
  rule     tier 0   numbered runtime rules (the system span)
  base     tier 0   the role statement the rules follow
  skill    tier 1   topic guidance, loaded by topic
  example  tier 1   worked examples
  evidence tier 2   retrieved documents (lowered by later chapters)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace

KIND_TIERS = {"base": 0, "rule": 0, "skill": 1, "example": 1, "evidence": 2}


class CompileError(ValueError):
    """Raised when a pass must refuse rather than guess; carries its diagnostics."""

    def __init__(self, diagnostics):
        self.diagnostics = list(diagnostics)
        super().__init__("; ".join(d.message for d in self.diagnostics))


@dataclass(frozen=True)
class Diagnostic:
    code: str          # e.g. "E-TIER", "W-WITHHELD", "E-SAME-TIER", "E-EXAMPLE-CITES"
    severity: str      # "error" | "warning" | "info"
    node: str          # node id the diagnostic is about
    message: str


@dataclass(frozen=True)
class Node:
    node_id: str                   # stable within a program, e.g. "rule:precedence", "skill:roof"
    kind: str
    tier: int
    text: str
    topics: tuple[str, ...] = ()
    negates: tuple[str, ...] = ()  # rule names this node countermands (annotation; never rendered)
    prefers: str = ""              # the document kind it steers towards (annotation)
    source: str = ""               # provenance: which artefact and version it came from
    attrs: tuple = ()              # sorted (key, value) pairs; hashable metadata

    def fingerprint(self) -> str:
        """Content identity: kind, tier and text. Provenance does not change what the model sees."""
        return hashlib.sha256(json.dumps([self.kind, self.tier, self.text]).encode()).hexdigest()[:12]

    def attr(self, key, default=None):
        return dict(self.attrs).get(key, default)


@dataclass(frozen=True)
class Program:
    version: str
    nodes: tuple[Node, ...]
    diagnostics: tuple[Diagnostic, ...] = ()
    passes: tuple[str, ...] = ()   # names of the passes applied, in order

    def by_kind(self, kind: str) -> list[Node]:
        return [n for n in self.nodes if n.kind == kind]

    def get(self, node_id: str) -> Node | None:
        return next((n for n in self.nodes if n.node_id == node_id), None)

    def with_(self, *, nodes=None, diagnostics=(), pass_name=None, version=None) -> "Program":
        return replace(self, nodes=tuple(self.nodes if nodes is None else nodes),
                       diagnostics=self.diagnostics + tuple(diagnostics),
                       passes=self.passes + ((pass_name,) if pass_name else ()),
                       version=version or self.version)

    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "error"]
