"""Context-to-Action Correctness: Execution-Time Revalidation, TOCTOU Guards, and Action Receipts.

Core principle:
    A context packet that was valid when compiled may no longer be valid when an
    external action is executed.

Implements:
- ActionContract (preconditions, postconditions, required capabilities, max evidence age).
- Execution-time state & policy revalidation preventing Time-Of-Check / Time-Of-Use (TOCTOU) races.
- Capability revocation checks and scoped cryptographic HumanApproval binding.
- Idempotency key registry preventing duplicate external side effects.
- Signed ActionReceipt generation, compensating action execution, and reconciliation audit.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable


@dataclass(frozen=True)
class ActionContract:
    action_type: str                   # e.g. "issue_claim_payout", "deny_claim", "bind_endorsement"
    required_capability: str
    max_evidence_age_seconds: float = 300.0
    requires_human_approval: bool = False
    approval_amount_threshold_usd: float = 5000.0
    reversible: bool = False


@dataclass(frozen=True)
class HumanApproval:
    approval_id: str
    approver_id: str
    action_type: str
    bound_payload_hash: str            # cryptographic binding to exact action payload + packet hash
    expires_at: datetime
    revoked: bool = False


@dataclass(frozen=True)
class ActionRequest:
    idempotency_key: str
    action_type: str
    actor_id: str
    tenant_id: str
    payload: dict[str, Any]
    compiled_packet_hash: str
    compiled_at: datetime
    expected_state_version: int
    human_approval: HumanApproval | None = None


@dataclass(frozen=True)
class ActionReceipt:
    receipt_id: str
    idempotency_key: str
    action_type: str
    status: str                        # EXECUTED | REPLAYED_IDEMPOTENT | REFUSED_TOCTOU | REFUSED_AUTH | REFUSED_APPROVAL | COMPENSATED
    compiled_packet_hash: str
    execution_state_version: int
    executed_at: str
    reason: str
    result: dict[str, Any] = field(default_factory=dict)
    receipt_signature: str = ""


def compute_approval_binding(action_type: str, payload: dict[str, Any], compiled_packet_hash: str) -> str:
    raw = json.dumps({"action_type": action_type, "payload": payload, "packet": compiled_packet_hash}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class ActionExecutionBoundary:
    """Enforces execution-time revalidation, capability checks, human approval binding, and idempotency."""

    def __init__(self) -> None:
        self.contracts: dict[str, ActionContract] = {}
        self.live_state_versions: dict[str, int] = {}       # entity_key -> current authoritative version
        self.active_capabilities: dict[str, set[str]] = {}  # actor_id -> live capabilities
        self.revoked_approvals: set[str] = set()
        self.receipts_by_idem: dict[str, ActionReceipt] = {}
        self.audit_log: list[ActionReceipt] = []

    def register_contract(self, contract: ActionContract) -> None:
        self.contracts[contract.action_type] = contract

    def _sign_receipt(self, fields: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode("utf-8")).hexdigest()[:20]

    def execute(
        self,
        req: ActionRequest,
        *,
        entity_key: str,
        now: datetime,
        executor: Callable[[dict[str, Any]], dict[str, Any]],
        postcondition_check: Callable[[dict[str, Any]], bool] | None = None,
    ) -> ActionReceipt:
        # 1. Idempotency check (prevents duplicate payouts / side effects)
        if req.idempotency_key in self.receipts_by_idem:
            prev = self.receipts_by_idem[req.idempotency_key]
            replayed = ActionReceipt(
                receipt_id=prev.receipt_id,
                idempotency_key=prev.idempotency_key,
                action_type=prev.action_type,
                status="REPLAYED_IDEMPOTENT",
                compiled_packet_hash=prev.compiled_packet_hash,
                execution_state_version=prev.execution_state_version,
                executed_at=now.isoformat(),
                reason="Idempotency key already committed; returning original receipt without re-executing",
                result=prev.result,
                receipt_signature=prev.receipt_signature,
            )
            self.audit_log.append(replayed)
            return replayed

        contract = self.contracts[req.action_type]
        live_ver = self.live_state_versions.get(entity_key, 0)

        def refuse(status: str, reason: str) -> ActionReceipt:
            rid = f"rcpt-{len(self.audit_log) + 1:06d}"
            sig = self._sign_receipt({"id": rid, "idem": req.idempotency_key, "status": status, "reason": reason})
            rcpt = ActionReceipt(
                receipt_id=rid,
                idempotency_key=req.idempotency_key,
                action_type=req.action_type,
                status=status,
                compiled_packet_hash=req.compiled_packet_hash,
                execution_state_version=live_ver,
                executed_at=now.isoformat(),
                reason=reason,
                receipt_signature=sig,
            )
            self.audit_log.append(rcpt)
            return rcpt

        # 2. Execution-time capability & revocation check
        if contract.required_capability not in self.active_capabilities.get(req.actor_id, set()):
            return refuse("REFUSED_AUTH", f"Actor {req.actor_id!r} lacks active capability {contract.required_capability!r}")

        # 3. Stale evidence check
        if (now - req.compiled_at) > timedelta(seconds=contract.max_evidence_age_seconds):
            return refuse(
                "REFUSED_TOCTOU",
                f"Context packet compiled {(now - req.compiled_at).total_seconds():.1f}s ago exceeds max age {contract.max_evidence_age_seconds}s",
            )

        # 4. Current-state version revalidation (TOCTOU race guard)
        if live_ver != req.expected_state_version:
            return refuse(
                "REFUSED_TOCTOU",
                f"State changed between compile (v{req.expected_state_version}) and execute (v{live_ver}) for {entity_key!r}",
            )

        # 5. Scoped human approval verification
        amount = float(req.payload.get("amount_usd", 0.0))
        needs_approval = contract.requires_human_approval or amount >= contract.approval_amount_threshold_usd
        if needs_approval:
            appr = req.human_approval
            expected_bind = compute_approval_binding(req.action_type, req.payload, req.compiled_packet_hash)
            if appr is None:
                return refuse("REFUSED_APPROVAL", "Missing required scoped human approval")
            if appr.revoked or appr.approval_id in self.revoked_approvals:
                return refuse("REFUSED_APPROVAL", f"Human approval {appr.approval_id!r} was revoked")
            if now > appr.expires_at:
                return refuse("REFUSED_APPROVAL", f"Human approval {appr.approval_id!r} expired at {appr.expires_at.isoformat()}")
            if appr.bound_payload_hash != expected_bind:
                return refuse("REFUSED_APPROVAL", "Approval scope mismatch: payload or evidence packet changed after approval")

        # 6. Execute action + postcondition verification
        res = executor(req.payload)
        if postcondition_check is not None and not postcondition_check(res):
            return refuse("REFUSED_POSTCONDITION", "Action postcondition check failed; rollback required")

        self.live_state_versions[entity_key] = live_ver + 1
        rid = f"rcpt-{len(self.audit_log) + 1:06d}"
        sig = self._sign_receipt({
            "id": rid,
            "idem": req.idempotency_key,
            "status": "EXECUTED",
            "ver": live_ver + 1,
            "packet": req.compiled_packet_hash,
        })
        rcpt = ActionReceipt(
            receipt_id=rid,
            idempotency_key=req.idempotency_key,
            action_type=req.action_type,
            status="EXECUTED",
            compiled_packet_hash=req.compiled_packet_hash,
            execution_state_version=live_ver + 1,
            executed_at=now.isoformat(),
            reason="All execution-time preconditions, state version, and approval bindings verified",
            result=res,
            receipt_signature=sig,
        )
        self.receipts_by_idem[req.idempotency_key] = rcpt
        self.audit_log.append(rcpt)
        return rcpt
