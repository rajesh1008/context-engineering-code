"""Unified typed Intermediate Representation (IR) for the Enterprise Context Compiler.

Extends `contextlab.compiler.ir` with full enterprise record kinds, epistemic
annotations, bitemporal validity metadata, tenant/entitlement scopes, evidence
dependency DAGs, and deterministic SHA-256 content addressing.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from enum import Enum
from typing import Any

from contextlab.compiler.ir import CompileError, Diagnostic, KIND_TIERS, Node, Program

ENTERPRISE_KIND_TIERS: dict[str, int] = {
    **KIND_TIERS,
    "policy": 0,
    "contract": 0,
    "demonstration": 1,
    "tool_schema": 1,
    "fact": 2,
    "observation": 2,
    "hypothesis": 3,
    "assumption": 3,
    "memory": 2,
    "user_turn": 4,
}


class EpistemicStatus(str, Enum):
    AUTHORITATIVE_POLICY = "authoritative_policy"
    VERIFIED_FACT = "verified_fact"
    OBSERVATION = "observation"
    INFERENCE = "inference"
    HYPOTHESIS = "hypothesis"
    ASSUMPTION = "assumption"
    DECISION = "decision"
    UNVERIFIED_CLAIM = "unverified_claim"


@dataclass(frozen=True)
class Provenance:
    source_id: str
    source_version: str
    authority_rank: int = 10          # lower number = higher authority (0 = regulatory/bulletin)
    source_origin: str = "document"   # document | database | sensor | user | agent
    independent_group: str = ""       # identifies independent lineage to detect circular corroboration
    ingested_at: str = ""             # ISO-8601 UTC timestamp
    checksum: str = ""


@dataclass(frozen=True)
class EntitlementScope:
    tenant_id: str
    allowed_roles: tuple[str, ...] = ("adjuster", "admin")
    jurisdiction: str = "ALL"
    purpose_tags: tuple[str, ...] = ("claims_adjudication",)
    residency_region: str = "US"
    classification: str = "internal"  # public | internal | confidential | restricted


@dataclass(frozen=True)
class TemporalWindow:
    valid_from: date | None = None
    valid_to: date | None = None          # exclusive
    recorded_from: datetime | None = None
    recorded_to: datetime | None = None   # exclusive

    def valid_on(self, d: date) -> bool:
        return (self.valid_from is None or d >= self.valid_from) and (
            self.valid_to is None or d < self.valid_to
        )

    def known_at(self, t: datetime) -> bool:
        return (self.recorded_from is None or t >= self.recorded_from) and (
            self.recorded_to is None or t < self.recorded_to
        )


@dataclass(frozen=True)
class ContextRecord:
    """First-class typed IR unit carrying semantics, provenance, scope, and dependencies."""

    record_id: str
    kind: str
    text: str
    tokens: int
    tier: int | None = None
    epistemic: EpistemicStatus = EpistemicStatus.VERIFIED_FACT
    provenance: Provenance | None = None
    scope: EntitlementScope | None = None
    temporal: TemporalWindow = field(default_factory=TemporalWindow)
    dependencies: tuple[str, ...] = ()
    mandatory: bool = False
    utility: float = 0.0
    confidence: float = 1.0
    language: str = "en"
    metadata: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.tier is None:
            object.__setattr__(self, "tier", ENTERPRISE_KIND_TIERS.get(self.kind, 2))

    def fingerprint(self) -> str:
        payload = {
            "record_id": self.record_id,
            "kind": self.kind,
            "tier": self.tier,
            "text": self.text,
            "epistemic": self.epistemic.value,
            "mandatory": self.mandatory,
            "language": self.language,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    def to_node(self) -> Node:
        attrs = dict(self.metadata)
        attrs.update({
            "epistemic": self.epistemic.value,
            "tokens": self.tokens,
            "mandatory": self.mandatory,
            "utility": round(self.utility, 6),
            "confidence": round(self.confidence, 6),
            "language": self.language,
            "dependencies": ",".join(self.dependencies),
        })
        if self.scope is not None:
            attrs["tenant_id"] = self.scope.tenant_id
            attrs["jurisdiction"] = self.scope.jurisdiction
            attrs["residency"] = self.scope.residency_region
        if self.provenance is not None:
            attrs["authority_rank"] = self.provenance.authority_rank
            attrs["source_origin"] = self.provenance.source_origin
            attrs["independent_group"] = self.provenance.independent_group
        return Node(
            node_id=self.record_id,
            kind=self.kind if self.kind in KIND_TIERS else "evidence",
            tier=KIND_TIERS.get(self.kind, 2),
            text=self.text,
            source=f"{self.provenance.source_id}@{self.provenance.source_version}" if self.provenance else self.record_id,
            attrs=tuple(sorted((str(k), str(v)) for k, v in attrs.items())),
        )


@dataclass(frozen=True)
class ContextIR:
    """Immutable compiled context intermediate representation with dependency graph and audit trail."""

    program_id: str
    version: str
    tenant_id: str
    user_role: str
    jurisdiction: str
    as_of_valid: date
    as_of_known: datetime
    records: tuple[ContextRecord, ...]
    token_budget: int = 8192
    output_reservation: int = 1024
    reasoning_reservation: int = 0
    diagnostics: tuple[Diagnostic, ...] = ()
    passes: tuple[str, ...] = ()

    @property
    def available_input_budget(self) -> int:
        return max(0, self.token_budget - self.output_reservation - self.reasoning_reservation)

    def by_id(self) -> dict[str, ContextRecord]:
        return {r.record_id: r for r in self.records}

    def total_tokens(self) -> int:
        return sum(r.tokens for r in self.records)

    def dependency_closure(self, seed_ids: list[str] | tuple[str, ...]) -> list[str]:
        """Return deterministic topological dependency closure for seed record IDs."""
        index = self.by_id()
        visited: set[str] = set()
        visiting: set[str] = set()
        order: list[str] = []

        def dfs(rid: str) -> None:
            if rid in visited:
                return
            if rid in visiting:
                raise CompileError([
                    Diagnostic("E-DEP-CYCLE", "error", rid, f"Circular evidence dependency involving {rid}")
                ])
            if rid not in index:
                raise CompileError([
                    Diagnostic("E-DEP-MISSING", "error", rid, f"Missing required dependency {rid}")
                ])
            visiting.add(rid)
            for dep in index[rid].dependencies:
                dfs(dep)
            visiting.remove(rid)
            visited.add(rid)
            order.append(rid)

        for sid in seed_ids:
            dfs(sid)
        return order

    def with_(
        self,
        *,
        records: tuple[ContextRecord, ...] | list[ContextRecord] | None = None,
        diagnostics: tuple[Diagnostic, ...] | list[Diagnostic] = (),
        pass_name: str | None = None,
    ) -> "ContextIR":
        return replace(
            self,
            records=tuple(self.records if records is None else records),
            diagnostics=self.diagnostics + tuple(diagnostics),
            passes=self.passes + ((pass_name,) if pass_name else ()),
        )

    def content_hash(self) -> str:
        payload = {
            "program_id": self.program_id,
            "version": self.version,
            "tenant_id": self.tenant_id,
            "jurisdiction": self.jurisdiction,
            "as_of_valid": self.as_of_valid.isoformat(),
            "as_of_known": self.as_of_known.isoformat(),
            "records": [[r.record_id, r.fingerprint()] for r in self.records],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


__all__ = [
    "CompileError",
    "ContextIR",
    "ContextRecord",
    "Diagnostic",
    "ENTERPRISE_KIND_TIERS",
    "EntitlementScope",
    "EpistemicStatus",
    "KIND_TIERS",
    "Node",
    "Program",
    "Provenance",
    "TemporalWindow",
]
