"""Temporal Knowledge and Bitemporal Enterprise Context Graphs.

Unifies:
- Bitemporal knowledge graph nodes and typed temporal edges (valid_from/valid_to
  and recorded_from/recorded_to).
- Historical as_of(valid_at, known_at) subgraph reconstruction.
- Ontology versioning and SHACL shape validation (delegating to `contextlab.constraints`).
- Decision lineage with W3C PROV-O JSON-LD export (closing A05.4).
- Hybrid graph-traversal + vector-retrieval integration.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Sequence

from contextlab.constraints import NodeShape, PropertyShape, SHACLReport, validate_shacl


@dataclass(frozen=True)
class TemporalNode:
    node_id: str
    node_type: str                    # Policy | Bulletin | Endorsement | Entity | Decision | Exception | Outcome
    label: str
    properties: dict[str, Any]
    valid_from: date
    valid_to: date | None
    recorded_from: datetime
    recorded_to: datetime | None = None
    canonical_entity_id: str | None = None

    def active_as_of(self, valid_at: date, known_at: datetime) -> bool:
        v_ok = valid_at >= self.valid_from and (self.valid_to is None or valid_at < self.valid_to)
        t_ok = known_at >= self.recorded_from and (self.recorded_to is None or known_at < self.recorded_to)
        return v_ok and t_ok


@dataclass(frozen=True)
class TemporalEdge:
    edge_id: str
    src_id: str
    dst_id: str
    relation: str                     # SUPERSEDES | GOVERNS | CITES | APPROVED_BY | EXCEPTION_TO | CAUSED | DERIVED_FROM
    valid_from: date
    valid_to: date | None
    recorded_from: datetime
    recorded_to: datetime | None = None
    weight: float = 1.0

    def active_as_of(self, valid_at: date, known_at: datetime) -> bool:
        v_ok = valid_at >= self.valid_from and (self.valid_to is None or valid_at < self.valid_to)
        t_ok = known_at >= self.recorded_from and (self.recorded_to is None or known_at < self.recorded_to)
        return v_ok and t_ok


LAKESHORE_ONTOLOGY_SHAPES: tuple[NodeShape, ...] = (
    NodeShape(
        shape_id="lakeshore:DecisionShape",
        target_class="Decision",
        properties=(
            PropertyShape("claim_id", min_count=1, max_count=1, datatype=str),
            PropertyShape("outcome", min_count=1, max_count=1, allowed_values=("COVERED", "DENIED", "PARTIAL", "ESCALATED")),
            PropertyShape("governing_doc_id", min_count=1, datatype=str),
        ),
    ),
    NodeShape(
        shape_id="lakeshore:PolicyExceptionShape",
        target_class="Exception",
        properties=(
            PropertyShape("approver", min_count=1, max_count=1, datatype=str),
            PropertyShape("scope", min_count=1, max_count=1, datatype=str),
            PropertyShape("expires_on", min_count=1, max_count=1, datatype=str),
        ),
    ),
)


class BitemporalContextGraph:
    """Append-only bitemporal enterprise context graph supporting as-of queries and PROV-O export."""

    def __init__(self, ontology_version: str = "2.0.0") -> None:
        self.ontology_version = ontology_version
        self.nodes: list[TemporalNode] = []
        self.edges: list[TemporalEdge] = []

    def add_node(self, node: TemporalNode) -> None:
        self.nodes.append(node)

    def add_edge(self, edge: TemporalEdge) -> None:
        self.edges.append(edge)

    def snapshot_as_of(
        self, valid_at: date, known_at: datetime
    ) -> tuple[dict[str, TemporalNode], list[TemporalEdge]]:
        """Reconstruct exact graph state in force on `valid_at` as known at `known_at`."""
        active_nodes: dict[str, TemporalNode] = {}
        for n in self.nodes:
            if n.active_as_of(valid_at, known_at):
                active_nodes[n.node_id] = n
        active_edges = [
            e for e in self.edges
            if e.active_as_of(valid_at, known_at)
            and e.src_id in active_nodes
            and e.dst_id in active_nodes
        ]
        return active_nodes, active_edges

    def supersession_chain(self, node_id: str, valid_at: date, known_at: datetime) -> list[str]:
        """Follow SUPERSEDES edges forward to find the currently governing node at (valid_at, known_at)."""
        _, edges = self.snapshot_as_of(valid_at, known_at)
        chain = [node_id]
        visited = {node_id}
        cur = node_id
        while True:
            nxt = next((e.src_id for e in edges if e.relation == "SUPERSEDES" and e.dst_id == cur), None)
            if nxt is None or nxt in visited:
                break
            visited.add(nxt)
            chain.append(nxt)
            cur = nxt
        return chain

    def validate_ontology(self, valid_at: date, known_at: datetime, shapes: Sequence[NodeShape] = LAKESHORE_ONTOLOGY_SHAPES) -> SHACLReport:
        active_nodes, _ = self.snapshot_as_of(valid_at, known_at)
        flat = [{"id": n.node_id, "type": n.node_type, **n.properties} for n in active_nodes.values()]
        return validate_shacl(flat, shapes)

    def hybrid_expand(
        self,
        seed_node_ids: Sequence[str],
        *,
        valid_at: date,
        known_at: datetime,
        max_hops: int = 2,
    ) -> list[TemporalNode]:
        """Expand vector-retrieved seed nodes along active temporal edges up to `max_hops`."""
        active_nodes, active_edges = self.snapshot_as_of(valid_at, known_at)
        adj: dict[str, list[str]] = {}
        for e in active_edges:
            adj.setdefault(e.src_id, []).append(e.dst_id)
            adj.setdefault(e.dst_id, []).append(e.src_id)
        visited = {sid for sid in seed_node_ids if sid in active_nodes}
        frontier = list(visited)
        for _ in range(max_hops):
            nxt: list[str] = []
            for u in frontier:
                for v in adj.get(u, []):
                    if v not in visited and v in active_nodes:
                        visited.add(v)
                        nxt.append(v)
            frontier = nxt
        return [active_nodes[nid] for nid in sorted(visited)]

    def export_prov_o(self, decision_id: str, valid_at: date, known_at: datetime) -> dict[str, Any]:
        """Export W3C PROV-O JSON-LD lineage graph for a Decision node (closes A05.4)."""
        active_nodes, active_edges = self.snapshot_as_of(valid_at, known_at)
        if decision_id not in active_nodes:
            raise KeyError(f"Decision {decision_id!r} not active at ({valid_at}, {known_at})")
        dec = active_nodes[decision_id]
        used_entities = [e.dst_id for e in active_edges if e.src_id == decision_id and e.relation in ("CITES", "GOVERNS", "DERIVED_FROM")]
        approvers = [e.dst_id for e in active_edges if e.src_id == decision_id and e.relation == "APPROVED_BY"]
        exceptions = [e.src_id for e in active_edges if e.dst_id == decision_id and e.relation == "EXCEPTION_TO"]
        doc = {
            "@context": {
                "prov": "http://www.w3.org/ns/prov#",
                "lakeshore": "https://lakeshore.example/ontology/context#",
            },
            "@id": f"lakeshore:{dec.node_id}",
            "@type": ["prov:Activity", "lakeshore:ContextDecision"],
            "lakeshore:ontologyVersion": self.ontology_version,
            "lakeshore:validAt": valid_at.isoformat(),
            "lakeshore:knownAt": known_at.isoformat(),
            "prov:used": [f"lakeshore:{u}" for u in sorted(set(used_entities))],
            "prov:wasAssociatedWith": [f"lakeshore:{a}" for a in sorted(set(approvers))],
            "lakeshore:policyExceptions": [f"lakeshore:{x}" for x in sorted(set(exceptions))],
            "lakeshore:outcome": dec.properties.get("outcome", "UNKNOWN"),
            "lakeshore:claimId": dec.properties.get("claim_id", ""),
        }
        doc["lakeshore:lineageDigest"] = hashlib.sha256(
            json.dumps(doc, sort_keys=True).encode("utf-8")
        ).hexdigest()[:16]
        return doc
