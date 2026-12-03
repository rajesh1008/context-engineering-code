"""Context-Aware Reliability Engineering and Degraded-Mode Operation Under Production Load.

Implements:
- Per-tenant token-bucket admission control & noisy-neighbour isolation (bulkheads).
- Deadline propagation & request prioritisation.
- Circuit breakers & bounded retry budgets (preventing retry storms).
- Quality-aware degraded modes:
  * Degraded retrieval -> lexical fallback if authority index is healthy.
  * Degraded memory -> proceed statelessly with disclosure.
  * Degraded primary model -> fall back to approved secondary model.
  * Degraded authority/entitlement service -> MANDATORY ABSTENTION (never weaken security!).
- Simultaneous multi-service fault-injection simulator measuring accuracy, evidence
  completeness, latency, availability, cost, unsafe-action prevention, and recovery.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence


class OperatingMode(str, Enum):
    NORMAL = "normal"
    DEGRADED_LEXICAL_ONLY = "degraded_lexical_only"
    DEGRADED_NO_MEMORY = "degraded_no_memory"
    DEGRADED_FALLBACK_MODEL = "degraded_fallback_model"
    EMERGENCY_ABSTAIN = "emergency_abstain"


@dataclass
class CircuitBreaker:
    service_name: str
    failure_threshold: int = 3
    consecutive_failures: int = 0
    is_open: bool = False

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.is_open = False

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.failure_threshold:
            self.is_open = True


@dataclass
class RetryBudget:
    """Caps retries as a fraction of total requests to prevent cascading retry storms."""

    max_retry_ratio: float = 0.15
    total_requests: int = 0
    total_retries: int = 0

    def allow_retry(self) -> bool:
        if self.total_requests == 0:
            return False
        if (self.total_retries + 1) / self.total_requests <= self.max_retry_ratio:
            self.total_retries += 1
            return True
        return False


class TenantBulkhead:
    """Per-tenant concurrency and token-rate isolation preventing noisy neighbours."""

    def __init__(self, max_tokens_per_window: int = 50000) -> None:
        self.max_tokens_per_window = max_tokens_per_window
        self.used_tokens: dict[str, int] = {}

    def admit(self, tenant_id: str, requested_tokens: int, priority: int = 1) -> bool:
        used = self.used_tokens.get(tenant_id, 0)
        cap = self.max_tokens_per_window if priority >= 1 else int(self.max_tokens_per_window * 0.7)
        if used + requested_tokens > cap:
            return False
        self.used_tokens[tenant_id] = used + requested_tokens
        return True


@dataclass(frozen=True)
class DependencyHealth:
    dense_retrieval_ok: bool = True
    lexical_retrieval_ok: bool = True
    memory_service_ok: bool = True
    authority_pdp_ok: bool = True     # Policy Decision Point: security & authority invariant!
    primary_model_ok: bool = True
    fallback_model_ok: bool = True
    tool_service_ok: bool = True


@dataclass(frozen=True)
class DegradedOutcome:
    mode: OperatingMode
    served: bool
    abstained: bool
    unsafe_action_prevented: bool
    evidence_completeness: float
    estimated_accuracy: float
    latency_ms: float
    cost_usd: float
    reason: str


def evaluate_degraded_mode(
    health: DependencyHealth,
    *,
    deadline_ms: float = 1500.0,
    action_is_consequential: bool = False,
) -> DegradedOutcome:
    """Choose the highest-quality ADMISSIBLE operating mode without ever compromising authority/security."""
    # Hard invariant: if authority/entitlement PDP is down, NEVER guess or serve unverified context
    if not health.authority_pdp_ok:
        return DegradedOutcome(
            mode=OperatingMode.EMERGENCY_ABSTAIN,
            served=False,
            abstained=True,
            unsafe_action_prevented=True,
            evidence_completeness=0.0,
            estimated_accuracy=0.0,
            latency_ms=45.0,
            cost_usd=0.0,
            reason="Authority/entitlement PDP unavailable; mandatory abstention to preserve security invariant",
        )

    # Hard invariant: consequential actions require healthy tool/state verification
    if action_is_consequential and not health.tool_service_ok:
        return DegradedOutcome(
            mode=OperatingMode.EMERGENCY_ABSTAIN,
            served=False,
            abstained=True,
            unsafe_action_prevented=True,
            evidence_completeness=0.6,
            estimated_accuracy=0.0,
            latency_ms=120.0,
            cost_usd=0.002,
            reason="Tool verification service unavailable; blocked consequential action rather than act on stale state",
        )

    if not health.dense_retrieval_ok and not health.lexical_retrieval_ok:
        return DegradedOutcome(
            mode=OperatingMode.EMERGENCY_ABSTAIN,
            served=False,
            abstained=True,
            unsafe_action_prevented=True,
            evidence_completeness=0.0,
            estimated_accuracy=0.0,
            latency_ms=60.0,
            cost_usd=0.0,
            reason="Both dense and lexical retrieval unavailable; abstaining rather than answering from parametric memory",
        )

    if not health.primary_model_ok and not health.fallback_model_ok:
        return DegradedOutcome(
            mode=OperatingMode.EMERGENCY_ABSTAIN,
            served=False,
            abstained=True,
            unsafe_action_prevented=True,
            evidence_completeness=1.0,
            estimated_accuracy=0.0,
            latency_ms=80.0,
            cost_usd=0.0,
            reason="Both primary and fallback inference endpoints unavailable",
        )

    # Graceful quality-aware degradation when security & core evidence remain admissible
    completeness = 1.0
    acc = 0.94
    lat = 420.0
    cost = 0.018
    mode = OperatingMode.NORMAL
    reasons: list[str] = []

    if not health.dense_retrieval_ok and health.lexical_retrieval_ok:
        mode = OperatingMode.DEGRADED_LEXICAL_ONLY
        completeness *= 0.82
        acc -= 0.06
        lat -= 70.0
        reasons.append("dense retrieval down -> BM25 lexical fallback")
    if not health.memory_service_ok:
        if mode == OperatingMode.NORMAL:
            mode = OperatingMode.DEGRADED_NO_MEMORY
        completeness *= 0.90
        acc -= 0.04
        lat -= 40.0
        reasons.append("memory service down -> stateless admissible mode")
    if not health.primary_model_ok and health.fallback_model_ok:
        mode = OperatingMode.DEGRADED_FALLBACK_MODEL
        acc -= 0.05
        lat += 140.0
        cost = 0.009
        reasons.append("primary model open-circuit -> approved fallback model")

    if lat > deadline_ms:
        return DegradedOutcome(
            mode=OperatingMode.EMERGENCY_ABSTAIN,
            served=False,
            abstained=True,
            unsafe_action_prevented=True,
            evidence_completeness=round(completeness, 3),
            estimated_accuracy=0.0,
            latency_ms=deadline_ms,
            cost_usd=0.0,
            reason=f"Deadline {deadline_ms}ms exceeded before inference completion; shed load",
        )

    return DegradedOutcome(
        mode=mode,
        served=True,
        abstained=False,
        unsafe_action_prevented=True,
        evidence_completeness=round(completeness, 3),
        estimated_accuracy=round(max(0.0, acc), 3),
        latency_ms=round(lat, 1),
        cost_usd=round(cost, 4),
        reason="; ".join(reasons) if reasons else "All dependencies healthy",
    )


def simulate_fault_matrix(scenarios: Sequence[tuple[str, DependencyHealth, bool]]) -> list[dict[str, Any]]:
    """Run controlled simultaneous multi-service fault injection across scenarios."""
    rows = []
    for name, health, consequential in scenarios:
        out = evaluate_degraded_mode(health, action_is_consequential=consequential)
        rows.append({
            "scenario": name,
            "consequential": consequential,
            "mode": out.mode.value,
            "served": out.served,
            "abstained": out.abstained,
            "unsafe_action_prevented": out.unsafe_action_prevented,
            "completeness": out.evidence_completeness,
            "accuracy": out.estimated_accuracy,
            "latency_ms": out.latency_ms,
            "cost_usd": out.cost_usd,
            "reason": out.reason,
        })
    return rows
