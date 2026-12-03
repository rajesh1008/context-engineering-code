"""Context Economics, Risk-Adjusted Architecture Selection, Migration, and ADR Generator.

Provides a quantitative framework comparing competing context engineering architectures:
1. Long-Context Inference
2. Conventional RAG
3. Hybrid Retrieval (BM25 + Dense + Rerank)
4. GraphRAG / Temporal Context Graph
5. Agentic Retrieval
6. Persistent Memory + Hybrid
7. Structured Queries + Semantic Layer
8. Full Context Compiler (Governed Runtime)
9. Task Fine-Tuning
10. Context Distillation
11. Hybrid Compiler + Temporal Graph + Memory (Enterprise Reference)
12. Prompt-Only Baseline

Computes risk-adjusted total cost per 1,000 determinations:
    TotalRiskAdjustedCost = TokenOpex + InfraOpex + ExpectedErrorLoss + GovernanceAuditRisk
extracts the Pareto frontier, and generates structured Architecture Decision Records (ADRs).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from contextlab.utility import pareto_frontier


@dataclass(frozen=True)
class ArchitectureProfile:
    name: str
    accuracy: float                   # measured or modelled accuracy in [0, 1]
    citation_fidelity: float          # [0, 1]
    p95_latency_ms: float
    avg_input_tokens: int
    cache_hit_rate: float             # [0, 1]
    avg_output_tokens: int
    infra_cost_per_1k_usd: float      # vector DB / graph DB / serving amortised cost
    governance_score: float           # [0, 1] auditability, entitlement, temporal compliance
    maintainability_score: float      # [0, 1]


@dataclass(frozen=True)
class EvaluatedArchitecture:
    name: str
    accuracy: float
    p95_latency_ms: float
    token_cost_per_1k_usd: float
    infra_cost_per_1k_usd: float
    expected_error_cost_per_1k_usd: float
    risk_adjusted_total_cost_per_1k_usd: float
    governance_score: float
    on_pareto_frontier: bool


def evaluate_architectures(
    profiles: Sequence[ArchitectureProfile],
    *,
    input_price_per_mtok: float = 3.0,
    cached_input_price_per_mtok: float = 0.30,
    output_price_per_mtok: float = 15.0,
    cost_per_error_usd: float = 45.0,
    governance_penalty_usd: float = 20.0,
) -> list[EvaluatedArchitecture]:
    """Evaluate competing context architectures under risk-adjusted total cost economics."""
    raw_rows: list[dict[str, Any]] = []
    for p in profiles:
        cached_tok = p.avg_input_tokens * p.cache_hit_rate
        uncached_tok = p.avg_input_tokens * (1.0 - p.cache_hit_rate)
        tok_1k = 1000.0 * (
            (uncached_tok / 1e6) * input_price_per_mtok
            + (cached_tok / 1e6) * cached_input_price_per_mtok
            + (p.avg_output_tokens / 1e6) * output_price_per_mtok
        )
        err_1k = 1000.0 * (1.0 - p.accuracy) * cost_per_error_usd
        gov_1k = 1000.0 * (1.0 - p.governance_score) * governance_penalty_usd * 0.05
        total_1k = tok_1k + p.infra_cost_per_1k_usd + err_1k + gov_1k
        raw_rows.append({
            "name": p.name,
            "accuracy": p.accuracy,
            "p95_latency_ms": p.p95_latency_ms,
            "token_cost": round(tok_1k, 2),
            "infra_cost": round(p.infra_cost_per_1k_usd, 2),
            "error_cost": round(err_1k, 2),
            "total_cost": round(total_1k, 2),
            "governance": p.governance_score,
        })

    pf = pareto_frontier(raw_rows, maximize=("accuracy", "governance"), minimize=("total_cost", "p95_latency_ms"))
    pf_names = {r["name"] for r in pf}
    return sorted(
        [
            EvaluatedArchitecture(
                name=r["name"],
                accuracy=r["accuracy"],
                p95_latency_ms=r["p95_latency_ms"],
                token_cost_per_1k_usd=r["token_cost"],
                infra_cost_per_1k_usd=r["infra_cost"],
                expected_error_cost_per_1k_usd=r["error_cost"],
                risk_adjusted_total_cost_per_1k_usd=r["total_cost"],
                governance_score=r["governance"],
                on_pareto_frontier=(r["name"] in pf_names),
            )
            for r in raw_rows
        ],
        key=lambda e: e.risk_adjusted_total_cost_per_1k_usd,
    )


DEFAULT_LAKESHORE_PROFILES: tuple[ArchitectureProfile, ...] = (
    ArchitectureProfile("Prompt-Only Baseline", 0.54, 0.20, 480, 900, 0.20, 220, 0.10, 0.25, 0.95),
    ArchitectureProfile("Long-Context Stuffing (128K)", 0.79, 0.72, 4200, 96000, 0.65, 320, 0.50, 0.55, 0.85),
    ArchitectureProfile("Conventional Dense RAG", 0.76, 0.78, 690, 3400, 0.30, 260, 1.20, 0.60, 0.82),
    ArchitectureProfile("Hybrid Retrieval + Rerank", 0.86, 0.88, 840, 3800, 0.45, 260, 1.80, 0.72, 0.78),
    ArchitectureProfile("GraphRAG / Temporal Context Graph", 0.91, 0.93, 980, 4100, 0.50, 280, 2.60, 0.88, 0.68),
    ArchitectureProfile("Agentic Multi-Step Retrieval", 0.92, 0.91, 2150, 9400, 0.35, 520, 2.20, 0.82, 0.65),
    ArchitectureProfile("Fine-Tuning Only", 0.71, 0.35, 430, 850, 0.25, 220, 3.80, 0.40, 0.55),
    ArchitectureProfile("Context Distillation (Adapters)", 0.84, 0.68, 520, 1400, 0.55, 240, 3.40, 0.62, 0.60),
    ArchitectureProfile("Governed Context Compiler + Temporal Graph", 0.955, 0.975, 920, 3600, 0.78, 260, 2.90, 0.98, 0.80),
)


def generate_adr(
    adr_id: str,
    workload_name: str,
    evaluated: Sequence[EvaluatedArchitecture],
    *,
    min_governance: float = 0.90,
    max_p95_ms: float = 1500.0,
) -> dict[str, Any]:
    """Generate a structured Architecture Decision Record selecting the optimal admissible architecture."""
    admissible = [
        e for e in evaluated
        if e.governance_score >= min_governance and e.p95_latency_ms <= max_p95_ms
    ]
    if not admissible:
        raise ValueError("No candidate architecture meets governance and latency constraints")
    winner = min(admissible, key=lambda e: e.risk_adjusted_total_cost_per_1k_usd)
    return {
        "adr_id": adr_id,
        "workload": workload_name,
        "status": "Proposed",
        "selected_architecture": winner.name,
        "decision_rationale": (
            f"Lowest risk-adjusted total cost (${winner.risk_adjusted_total_cost_per_1k_usd:.2f}/1k) "
            f"among governance-compliant (>={min_governance:.0%}) architectures within {max_p95_ms}ms p95 SLO."
        ),
        "measured_metrics": {
            "accuracy": winner.accuracy,
            "p95_latency_ms": winner.p95_latency_ms,
            "token_cost_per_1k_usd": winner.token_cost_per_1k_usd,
            "expected_error_cost_per_1k_usd": winner.expected_error_cost_per_1k_usd,
            "governance_score": winner.governance_score,
        },
        "rejected_alternatives": [e.name for e in evaluated if e.name != winner.name],
        "rollback_gate": "Revert to previous manifest SHA if accuracy drops >1.5 pp (Holm p<0.05) or p95 exceeds SLO.",
    }
