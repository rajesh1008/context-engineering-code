"""Full Enterprise Context Compiler: 14-Stage Pipeline, Incremental Builds, Diffing, and Rollback.

Unifies:
- Typed `ContextIR` records & dependency DAG resolution.
- Deterministic admission & formal `ContextContract` verification.
- Constrained budget optimisation (exact knapsack for small sets, submodular
  diversity-aware greedy for large candidate pools) preserving mandatory evidence.
- Model-specific rendering (`anthropic`, `openai`, `gemini`, `openweight_chatml`).
- Reproducible build manifests, incremental compilation caching by record fingerprint,
  semantic manifest diffing, and deterministic version rollback.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Sequence

from contextlab.adapters import RenderedTargetPacket, compile_to_target
from contextlab.constraints import ContextContract, VerificationReport, check_contract, deterministic_admit
from contextlab.ir import CompileError, ContextIR, ContextRecord, Diagnostic
from contextlab.utility import (
    CandidateItem,
    ObjectiveWeights,
    select_exact_knapsack,
    select_greedy_submodular,
)


@dataclass(frozen=True)
class EnterpriseBuildResult:
    build_id: str
    compiled_ir: ContextIR
    rendered: RenderedTargetPacket
    verification: VerificationReport
    manifest: dict[str, Any]
    incremental_cache_hits: int
    incremental_cache_misses: int

    def manifest_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ManifestDiff:
    from_build_id: str
    to_build_id: str
    added_records: tuple[str, ...]
    removed_records: tuple[str, ...]
    changed_records: tuple[str, ...]
    token_delta: int
    target_changed: bool


class EnterpriseContextCompiler:
    """Stateful compiler driver supporting incremental builds, semantic diffing, and rollback."""

    def __init__(self, contract: ContextContract) -> None:
        self.contract = contract
        self._node_cache: dict[str, str] = {}            # record_id -> last compiled fingerprint
        self.build_history: list[EnterpriseBuildResult] = []

    def compile(
        self,
        ir: ContextIR,
        *,
        user_query: str,
        target: str = "anthropic",
        weights: ObjectiveWeights = ObjectiveWeights(),
        use_exact_threshold: int = 16,
        response_json_schema: dict[str, Any] | None = None,
    ) -> EnterpriseBuildResult:
        # Pass 1: Deterministic admission (tenant, role, jurisdiction, temporal, provenance, epistemic)
        admitted_ir = deterministic_admit(ir, self.contract)

        # Pass 2: Convert admitted records to constrained optimisation candidates
        candidates: list[CandidateItem] = []
        for r in admitted_ir.records:
            candidates.append(
                CandidateItem(
                    item_id=r.record_id,
                    tokens=r.tokens,
                    utility=r.utility if r.utility > 0 else (1.0 if r.mandatory else 0.4 * r.confidence),
                    cost_usd=r.tokens * 0.000003,
                    latency_ms=r.tokens * 0.02,
                    operational_risk=max(0.0, 1.0 - r.confidence) * 0.25,
                    admissible=True,
                    mandatory=r.mandatory,
                    dependencies=r.dependencies,
                    topic_tags=(r.kind, r.language),
                )
            )

        budget = min(admitted_ir.available_input_budget, self.contract.max_tokens)
        if len(candidates) <= use_exact_threshold:
            sel = select_exact_knapsack(candidates, budget, weights=weights)
            opt_pass = "optimise_exact_knapsack"
        else:
            sel = select_greedy_submodular(candidates, budget, weights=weights)
            opt_pass = "optimise_greedy_submodular"

        by_id = admitted_ir.by_id()
        selected_set = set(sel.selected_ids)
        # Preserve tier-first deterministic ordering: tier 0 policy -> tier 1 skills/demos -> tier 2 facts -> tier 3 hypotheses
        chosen_records = sorted(
            [by_id[rid] for rid in selected_set],
            key=lambda r: (r.tier if r.tier is not None else 2, not r.mandatory, r.provenance.authority_rank if r.provenance else 99, r.record_id),
        )
        optimised_ir = admitted_ir.with_(records=chosen_records, pass_name=opt_pass)

        # Pass 3: Formal contract verification
        ver = check_contract(optimised_ir, self.contract, input_records=ir.records)
        if not ver.passed:
            raise CompileError([
                Diagnostic(v.invariant_id, "error", v.record_id, v.message) for v in ver.violations
            ])

        # Pass 4: Incremental compilation hit/miss accounting
        hits = 0
        misses = 0
        for r in optimised_ir.records:
            fp = r.fingerprint()
            if self._node_cache.get(r.record_id) == fp:
                hits += 1
            else:
                misses += 1
                self._node_cache[r.record_id] = fp

        # Pass 5: Target-specific rendering
        rendered = compile_to_target(
            optimised_ir,
            target,
            user_query=user_query,
            response_json_schema=response_json_schema,
        )

        build_id = f"bld-{len(self.build_history) + 1:04d}-{optimised_ir.content_hash()[:8]}"
        manifest = {
            "build_id": build_id,
            "program_id": optimised_ir.program_id,
            "version": optimised_ir.version,
            "tenant_id": optimised_ir.tenant_id,
            "target": target,
            "passes": list(optimised_ir.passes),
            "input_tokens": optimised_ir.total_tokens(),
            "rendered_estimated_tokens": rendered.estimated_tokens,
            "content_hash": optimised_ir.content_hash(),
            "payload_sha256": rendered.payload_sha256,
            "records": {r.record_id: r.fingerprint() for r in optimised_ir.records},
            "verification_passed": ver.passed,
            "invariants_checked": list(ver.checked_invariants),
        }
        result = EnterpriseBuildResult(
            build_id=build_id,
            compiled_ir=optimised_ir,
            rendered=rendered,
            verification=ver,
            manifest=manifest,
            incremental_cache_hits=hits,
            incremental_cache_misses=misses,
        )
        self.build_history.append(result)
        return result

    @staticmethod
    def diff_builds(a: EnterpriseBuildResult, b: EnterpriseBuildResult) -> ManifestDiff:
        ra = a.manifest["records"]
        rb = b.manifest["records"]
        added = tuple(sorted(set(rb) - set(ra)))
        removed = tuple(sorted(set(ra) - set(rb)))
        changed = tuple(sorted(k for k in (set(ra) & set(rb)) if ra[k] != rb[k]))
        return ManifestDiff(
            from_build_id=a.build_id,
            to_build_id=b.build_id,
            added_records=added,
            removed_records=removed,
            changed_records=changed,
            token_delta=b.manifest["input_tokens"] - a.manifest["input_tokens"],
            target_changed=(a.manifest["target"] != b.manifest["target"]),
        )

    def rollback_to(self, build_id: str) -> EnterpriseBuildResult:
        for b in self.build_history:
            if b.build_id == build_id:
                return b
        raise KeyError(f"Build {build_id!r} not found in compiler history")
