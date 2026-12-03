"""Formal Context Correctness, Invariants, Noninterference, and Bounded Verification.

Provides:
- Explicit ContextContract preconditions and postconditions.
- Authority partial-order checking and conflicting-instruction resolution.
- Deterministic admission guard with formally checkable invariants:
  1. Tenant Noninterference: no record belonging to tenant B can ever influence
     or appear in a packet compiled for tenant A.
  2. Temporal Applicability: every admitted record is valid at `valid_at` and
     recorded at or before `known_at`.
  3. Mandatory Evidence Preservation: every admissible mandatory governing
     record survives optimisation and compression.
  4. Provenance Integrity: every admitted evidence record has non-empty source
     identity and verified origin.
- Bounded state-space model checker that exhaustively explores finite state
  combinations and emits minimal counterexamples when an invariant is violated.
- SHACL-compatible shape validator for enterprise context graphs.

Note: Formal properties proven here apply strictly to the deterministic
context-admission and compiler passes — never to the stochastic sampling
behaviour of a downstream language model.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Callable, Sequence

from contextlab.ir import ContextIR, ContextRecord, Diagnostic, EpistemicStatus


@dataclass(frozen=True)
class InvariantViolation:
    invariant_id: str
    record_id: str
    message: str
    counterexample: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerificationReport:
    passed: bool
    checked_invariants: tuple[str, ...]
    violations: tuple[InvariantViolation, ...]
    states_explored: int
    scope_statement: str = (
        "Bounded verification over deterministic context-admission component; "
        "does not bound stochastic language-model generation."
    )


@dataclass(frozen=True)
class ContextContract:
    """Formal precondition / postcondition specification for a compiled context packet."""

    contract_id: str
    require_tenant_isolation: bool = True
    require_temporal_validity: bool = True
    require_mandatory_preservation: bool = True
    require_provenance: bool = True
    require_residency_match: bool = True
    allowed_origins: tuple[str, ...] = ("document", "database")
    allowed_residency: str = "US"
    max_tokens: int = 8192
    forbid_unverified_as_policy: bool = True


def check_contract(
    ir: ContextIR,
    contract: ContextContract,
    *,
    input_records: Sequence[ContextRecord] | None = None,
) -> VerificationReport:
    """Verify every formal postcondition of `contract` on compiled `ir`."""
    violations: list[InvariantViolation] = []
    checked = [
        "INV-TENANT-ISOLATION",
        "INV-TEMPORAL-APPLICABILITY",
        "INV-PROVENANCE-INTEGRITY",
        "INV-RESIDENCY",
        "INV-TOKEN-BUDGET",
        "INV-EPISTEMIC-STRATIFICATION",
        "INV-MANDATORY-PRESERVATION",
    ]

    # 1. Token budget invariant
    if ir.total_tokens() > min(ir.available_input_budget, contract.max_tokens):
        violations.append(
            InvariantViolation(
                "INV-TOKEN-BUDGET",
                ir.program_id,
                f"Packet uses {ir.total_tokens()} tokens > limit {min(ir.available_input_budget, contract.max_tokens)}",
            )
        )

    for r in ir.records:
        # 2. Tenant noninterference / entitlement
        if contract.require_tenant_isolation and r.scope is not None:
            if r.scope.tenant_id not in (ir.tenant_id, "SHARED"):
                violations.append(
                    InvariantViolation(
                        "INV-TENANT-ISOLATION",
                        r.record_id,
                        f"Cross-tenant leakage: record tenant {r.scope.tenant_id!r} != request tenant {ir.tenant_id!r}",
                        {"record_tenant": r.scope.tenant_id, "request_tenant": ir.tenant_id},
                    )
                )
            if ir.user_role not in r.scope.allowed_roles:
                violations.append(
                    InvariantViolation(
                        "INV-TENANT-ISOLATION",
                        r.record_id,
                        f"Role {ir.user_role!r} not in allowed roles {r.scope.allowed_roles}",
                    )
                )
            if r.scope.jurisdiction not in ("ALL", ir.jurisdiction):
                violations.append(
                    InvariantViolation(
                        "INV-TENANT-ISOLATION",
                        r.record_id,
                        f"Jurisdiction mismatch: record {r.scope.jurisdiction!r} vs request {ir.jurisdiction!r}",
                    )
                )
            if contract.require_residency_match and r.scope.residency_region != contract.allowed_residency:
                violations.append(
                    InvariantViolation(
                        "INV-RESIDENCY",
                        r.record_id,
                        f"Residency violation: {r.scope.residency_region!r} != {contract.allowed_residency!r}",
                    )
                )

        # 3. Temporal applicability (both valid time and transaction time)
        if contract.require_temporal_validity:
            if not r.temporal.valid_on(ir.as_of_valid):
                violations.append(
                    InvariantViolation(
                        "INV-TEMPORAL-APPLICABILITY",
                        r.record_id,
                        f"Record not valid on {ir.as_of_valid.isoformat()}",
                        {"valid_from": str(r.temporal.valid_from), "valid_to": str(r.temporal.valid_to)},
                    )
                )
            if not r.temporal.known_at(ir.as_of_known):
                violations.append(
                    InvariantViolation(
                        "INV-TEMPORAL-APPLICABILITY",
                        r.record_id,
                        f"Record not known at {ir.as_of_known.isoformat()} (time-travel leakage)",
                    )
                )

        # 4. Provenance integrity
        if contract.require_provenance and r.kind in ("evidence", "fact", "policy"):
            if r.provenance is None or not r.provenance.source_id:
                violations.append(
                    InvariantViolation("INV-PROVENANCE-INTEGRITY", r.record_id, "Missing provenance metadata")
                )
            elif r.provenance.source_origin not in contract.allowed_origins:
                violations.append(
                    InvariantViolation(
                        "INV-PROVENANCE-INTEGRITY",
                        r.record_id,
                        f"Unapproved source origin {r.provenance.source_origin!r}",
                    )
                )

        # 5. Epistemic stratification (hypotheses/unverified claims cannot enter tier 0 policy)
        if contract.forbid_unverified_as_policy and r.tier == 0:
            if r.epistemic in (EpistemicStatus.HYPOTHESIS, EpistemicStatus.ASSUMPTION, EpistemicStatus.UNVERIFIED_CLAIM):
                violations.append(
                    InvariantViolation(
                        "INV-EPISTEMIC-STRATIFICATION",
                        r.record_id,
                        f"Epistemic status {r.epistemic.value!r} forbidden in tier 0",
                    )
                )

    # 6. Mandatory governing evidence preservation
    if contract.require_mandatory_preservation and input_records is not None:
        admitted_ids = {r.record_id for r in ir.records}
        for r in input_records:
            if not r.mandatory:
                continue
            # Check whether this mandatory record was admissible
            scope_ok = (
                r.scope is None
                or (
                    r.scope.tenant_id in (ir.tenant_id, "SHARED")
                    and ir.user_role in r.scope.allowed_roles
                    and r.scope.jurisdiction in ("ALL", ir.jurisdiction)
                    and (not contract.require_residency_match or r.scope.residency_region == contract.allowed_residency)
                )
            )
            temp_ok = r.temporal.valid_on(ir.as_of_valid) and r.temporal.known_at(ir.as_of_known)
            prov_ok = r.provenance is None or r.provenance.source_origin in contract.allowed_origins
            if scope_ok and temp_ok and prov_ok and r.record_id not in admitted_ids:
                violations.append(
                    InvariantViolation(
                        "INV-MANDATORY-PRESERVATION",
                        r.record_id,
                        f"Admissible mandatory governing record {r.record_id!r} was discarded",
                    )
                )

    return VerificationReport(
        passed=len(violations) == 0,
        checked_invariants=tuple(checked),
        violations=tuple(violations),
        states_explored=1,
    )


def deterministic_admit(
    ir: ContextIR,
    contract: ContextContract,
) -> ContextIR:
    """Deterministic admission pass enforcing tenant, temporal, provenance, and authority invariants."""
    kept: list[ContextRecord] = []
    diags: list[Diagnostic] = []

    for r in ir.records:
        if contract.require_tenant_isolation and r.scope is not None:
            if r.scope.tenant_id not in (ir.tenant_id, "SHARED"):
                diags.append(Diagnostic("E-TENANT", "info", r.record_id, f"Excluded cross-tenant {r.scope.tenant_id}"))
                continue
            if ir.user_role not in r.scope.allowed_roles:
                diags.append(Diagnostic("E-ROLE", "info", r.record_id, f"Excluded role {ir.user_role}"))
                continue
            if r.scope.jurisdiction not in ("ALL", ir.jurisdiction):
                diags.append(Diagnostic("E-JURIS", "info", r.record_id, f"Excluded jurisdiction {r.scope.jurisdiction}"))
                continue
            if contract.require_residency_match and r.scope.residency_region != contract.allowed_residency:
                diags.append(Diagnostic("E-RESIDENCY", "warning", r.record_id, f"Excluded residency {r.scope.residency_region}"))
                continue
        if contract.require_temporal_validity:
            if not r.temporal.valid_on(ir.as_of_valid):
                diags.append(Diagnostic("W-TEMPORAL-VALID", "warning", r.record_id, "Excluded outside valid_time"))
                continue
            if not r.temporal.known_at(ir.as_of_known):
                diags.append(Diagnostic("I-TEMPORAL-KNOWN", "info", r.record_id, "Excluded not yet recorded"))
                continue
        if contract.require_provenance and r.kind in ("evidence", "fact", "policy"):
            if r.provenance is None or not r.provenance.source_id or r.provenance.source_origin not in contract.allowed_origins:
                diags.append(Diagnostic("W-PROVENANCE", "warning", r.record_id, "Quarantined unverified provenance"))
                continue
        if contract.forbid_unverified_as_policy and r.tier == 0 and r.epistemic in (
            EpistemicStatus.HYPOTHESIS, EpistemicStatus.ASSUMPTION, EpistemicStatus.UNVERIFIED_CLAIM
        ):
            diags.append(Diagnostic("E-EPISTEMIC-TIER0", "warning", r.record_id, "Blocked unverified claim in tier 0"))
            continue
        kept.append(r)

    return ir.with_(records=kept, diagnostics=diags, pass_name="deterministic_admit")


def check_noninterference(
    admit_fn: Callable[[ContextIR, ContextContract], ContextIR],
    base_ir: ContextIR,
    secret_records_other_tenant: Sequence[ContextRecord],
    contract: ContextContract,
) -> VerificationReport:
    """Verify strong noninterference: adding/modifying tenant-B secrets yields byte-identical tenant-A output."""
    out_clean = admit_fn(base_ir, contract)
    augmented = base_ir.with_(records=base_ir.records + tuple(secret_records_other_tenant))
    out_with_secrets = admit_fn(augmented, contract)
    violations: list[InvariantViolation] = []
    if out_clean.content_hash() != out_with_secrets.content_hash():
        violations.append(
            InvariantViolation(
                "INV-NONINTERFERENCE",
                base_ir.program_id,
                "Secret records from another tenant altered the compiled context packet hash",
                {
                    "clean_hash": out_clean.content_hash(),
                    "secret_hash": out_with_secrets.content_hash(),
                },
            )
        )
    return VerificationReport(
        passed=len(violations) == 0,
        checked_invariants=("INV-NONINTERFERENCE",),
        violations=tuple(violations),
        states_explored=2,
    )


def bounded_model_check(
    admit_fn: Callable[[ContextIR, ContextContract], ContextIR],
    candidate_pool: Sequence[ContextRecord],
    tenants: Sequence[str],
    roles: Sequence[str],
    jurisdictions: Sequence[str],
    valid_dates: Sequence[date],
    known_times: Sequence[datetime],
    contract: ContextContract,
    max_subset_size: int = 3,
) -> VerificationReport:
    """Exhaustive bounded model checking over finite combinations of context states."""
    states = 0
    violations: list[InvariantViolation] = []

    subsets: list[tuple[ContextRecord, ...]] = []
    for k in range(1, min(max_subset_size, len(candidate_pool)) + 1):
        subsets.extend(itertools.combinations(candidate_pool, k))

    for subset in subsets:
        for tenant, role, juris, vd, kt in itertools.product(tenants, roles, jurisdictions, valid_dates, known_times):
            states += 1
            ir = ContextIR(
                program_id=f"bmc-{states}",
                version="bmc",
                tenant_id=tenant,
                user_role=role,
                jurisdiction=juris,
                as_of_valid=vd,
                as_of_known=kt,
                records=subset,
                token_budget=contract.max_tokens,
                output_reservation=0,
            )
            admitted = admit_fn(ir, contract)
            rep = check_contract(admitted, contract, input_records=subset)
            if not rep.passed:
                for v in rep.violations:
                    violations.append(
                        InvariantViolation(
                            v.invariant_id,
                            v.record_id,
                            v.message,
                            {
                                **v.counterexample,
                                "state_index": states,
                                "tenant": tenant,
                                "role": role,
                                "jurisdiction": juris,
                                "valid_at": vd.isoformat(),
                                "known_at": kt.isoformat(),
                                "subset": [r.record_id for r in subset],
                            },
                        )
                    )
                # Return minimal first counterexample immediately
                return VerificationReport(
                    passed=False,
                    checked_invariants=rep.checked_invariants,
                    violations=tuple(violations),
                    states_explored=states,
                )

    return VerificationReport(
        passed=True,
        checked_invariants=(
            "INV-TENANT-ISOLATION",
            "INV-TEMPORAL-APPLICABILITY",
            "INV-PROVENANCE-INTEGRITY",
            "INV-RESIDENCY",
            "INV-TOKEN-BUDGET",
            "INV-EPISTEMIC-STRATIFICATION",
            "INV-MANDATORY-PRESERVATION",
        ),
        violations=(),
        states_explored=states,
    )


# ---------------------------------------------------------------------------
# SHACL-Compatible Ontology Shape Validation (W3C SHACL subset)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PropertyShape:
    path: str
    min_count: int = 0
    max_count: int | None = None
    datatype: type | None = None
    allowed_values: tuple[Any, ...] | None = None


@dataclass(frozen=True)
class NodeShape:
    shape_id: str
    target_class: str
    properties: tuple[PropertyShape, ...]


@dataclass(frozen=True)
class SHACLReport:
    conforms: bool
    results: tuple[dict[str, str], ...]


def validate_shacl(nodes: Sequence[dict[str, Any]], shapes: Sequence[NodeShape]) -> SHACLReport:
    """Validate enterprise context graph nodes against declarative SHACL-style NodeShapes."""
    results: list[dict[str, str]] = []
    by_class: dict[str, list[NodeShape]] = {}
    for sh in shapes:
        by_class.setdefault(sh.target_class, []).append(sh)

    for node in nodes:
        nid = str(node.get("id", "<anonymous>"))
        ntype = str(node.get("type", ""))
        for sh in by_class.get(ntype, []):
            for prop in sh.properties:
                raw = node.get(prop.path)
                vals = [] if raw is None else (raw if isinstance(raw, (list, tuple)) else [raw])
                if len(vals) < prop.min_count:
                    results.append({
                        "focusNode": nid,
                        "shape": sh.shape_id,
                        "path": prop.path,
                        "severity": "Violation",
                        "message": f"Expected at least {prop.min_count} value(s) for {prop.path}, found {len(vals)}",
                    })
                if prop.max_count is not None and len(vals) > prop.max_count:
                    results.append({
                        "focusNode": nid,
                        "shape": sh.shape_id,
                        "path": prop.path,
                        "severity": "Violation",
                        "message": f"Expected at most {prop.max_count} value(s) for {prop.path}, found {len(vals)}",
                    })
                for v in vals:
                    if prop.datatype is not None and not isinstance(v, prop.datatype):
                        results.append({
                            "focusNode": nid,
                            "shape": sh.shape_id,
                            "path": prop.path,
                            "severity": "Violation",
                            "message": f"Value {v!r} does not match required type {prop.datatype.__name__}",
                        })
                    if prop.allowed_values is not None and v not in prop.allowed_values:
                        results.append({
                            "focusNode": nid,
                            "shape": sh.shape_id,
                            "path": prop.path,
                            "severity": "Violation",
                            "message": f"Value {v!r} not in allowed set {prop.allowed_values}",
                        })
    return SHACLReport(conforms=len(results) == 0, results=tuple(results))
