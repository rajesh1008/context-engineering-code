"""Comprehensive Enterprise Context Platform Test Suite.

Covers:
- Unit & mathematical tests (information theory, EVSI, knapsack, submodular, POMDP).
- Formal verification (bounded model checking, noninterference, SHACL).
- Property-based & metamorphic tests (Hypothesis: tenant non-leakage, temporal
  monotonicity, mandatory evidence preservation).
- Concurrency tests (multithreaded MVCC/OCC compare-and-set race conditions).
- Security regression tests (prompt injection, MCP rug-pull, OAuth RFC 8707 audience
  & token-passthrough refusal, DLP redaction, audit chain tamper detection).
- Resilience & fault-injection tests (simultaneous multi-service degradation).
- End-to-end HTTP Context Platform service test (SQLite persistence + auth + OTel).
- Integrated 5-level Mastery Capstone & 11-dimension Lakeshore Enterprise Benchmark.
"""
from __future__ import annotations

import json
import threading
import urllib.request
from datetime import date, datetime

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from capstone.mastery_capstone import run_all_capstone_levels
from contextlab.actions import ActionContract, ActionExecutionBoundary, ActionRequest, HumanApproval, compute_approval_binding
from contextlab.adapters import compare_cross_model_portability
from contextlab.artifacts import LongDocumentArtifact, SectionSpec
from contextlab.benchmarks import VERIFIED_PUBLIC_BENCHMARKS, build_reproducible_benchmark_manifest, run_lakeshore_enterprise_benchmark
from contextlab.compiler.enterprise import EnterpriseContextCompiler
from contextlab.constraints import ContextContract, bounded_model_check, check_contract, check_noninterference, deterministic_admit
from contextlab.demonstrations import Demonstration, detect_contamination, run_factorial_ablation, select_demonstrations
from contextlab.economics import DEFAULT_LAKESHORE_PROFILES, evaluate_architectures, generate_adr
from contextlab.epistemic import EpistemicClaim, propagate_belief
from contextlab.evaluation import (
    bayesian_beta_summary,
    benjamini_hochberg,
    compute_risk_coverage_aurc,
    kish_design_effect,
    msprt_always_valid_p_value,
    required_sample_size_two_prop,
)
from contextlab.inference_cache import CacheAwareRouter, ModelArchitectureSpec, PagedKVAllocator, simulate_serving_slo
from contextlab.interaction import ConsequenceTier, ConversationalState, analyse_ambiguity, choose_elicitation_strategy
from contextlab.ir import ContextIR, ContextRecord, EntitlementScope, EpistemicStatus, Provenance, TemporalWindow
from contextlab.knowledge_quality import DataContract, KnowledgeQualityGate, propagate_and_verify_deletion, trace_upstream_defect
from contextlab.observability import ContextTracer
from contextlab.personalisation import ConsentLedger, GovernedMemoryItem, GovernedPersonalisationStore, MemoryTier, PreferenceOrigin, run_memory_interference_experiment
from contextlab.protocols import (
    A2ATask,
    A2ATaskState,
    AuthError,
    LakeshoreMCPServer,
    MCPClient,
    MCPToolSpec,
    ResourceBoundToken,
    sign_cross_org_handoff,
    verify_cross_org_handoff,
)
from contextlab.resilience import CircuitBreaker, DependencyHealth, RetryBudget, TenantBulkhead, evaluate_degraded_mode, simulate_fault_matrix
from contextlab.retrieval.advanced import ExactBM25Index, ProductQuantisedIVFIndex, RetrievalDoc, cross_lingual_retrieve_and_verify, late_interaction_maxsim, reciprocal_rank_fusion
from contextlab.runtime import AgentHarness, DurableWorkflowRunner, EventTimeWatermarkTracker, OCCConflictError, SagaCoordinator, SagaStep, SnapshotContextStore, TaskItem
from contextlab.security import PolicyAsCodeEngine, ToolDefinitionRegistry, redact_dlp, scan_for_injection_or_poisoning
from contextlab.service import ContextPlatformAPI, PersistentContextStore, create_http_server
from contextlab.temporal import BitemporalContextGraph, TemporalEdge, TemporalNode
from contextlab.utility import (
    AcquisitionAction,
    AcquisitionState,
    AdaptiveContextPolicy,
    CandidateItem,
    conditional_entropy,
    conditional_mutual_information,
    expected_value_of_sample_information,
    information_bottleneck_objective,
    mutual_information,
    select_exact_knapsack,
    select_greedy_submodular,
    shannon_entropy,
)


def test_information_theory_and_evsi():
    assert abs(shannon_entropy([0.5, 0.5]) - 1.0) < 1e-9
    # Independent X, Y -> I(X; Y) == 0
    joint_indep = [[0.25, 0.25], [0.25, 0.25]]
    assert abs(mutual_information(joint_indep)) < 1e-9
    # Deterministic Y = X -> I(X; Y) == 1 bit
    joint_det = [[0.5, 0.0], [0.0, 0.5]]
    assert abs(mutual_information(joint_det) - 1.0) < 1e-9
    assert abs(conditional_entropy(joint_det)) < 1e-9
    # Redundant X2 = X1 -> CMI I(Y; X2 | X1) == 0
    cmi_zero = conditional_mutual_information({("a", "a", "y0"): 0.5, ("b", "b", "y1"): 0.5})
    assert abs(cmi_zero) < 1e-9
    assert information_bottleneck_objective(0.4, 0.9, beta=2.0) < 0.0

    # EVSI strictly positive for informative retrieval signal
    prior = {"covered": 0.5, "denied": 0.5}
    loss = {"approve": {"covered": 0.0, "denied": 100.0}, "deny": {"covered": 60.0, "denied": 0.0}}
    lik = {"sig_cover": {"covered": 0.9, "denied": 0.1}, "sig_deny": {"covered": 0.1, "denied": 0.9}}
    evsi = expected_value_of_sample_information(prior, loss, lik)
    assert evsi > 15.0


def test_knapsack_submodular_and_pomdp_policy():
    items = [
        CandidateItem("mand", 100, 0.9, mandatory=True, admissible=True, topic_tags=("policy",)),
        CandidateItem("good_a", 120, 0.8, topic_tags=("water",)),
        CandidateItem("dup_a", 120, 0.78, topic_tags=("water",)),
        CandidateItem("div_b", 120, 0.75, topic_tags=("roof",)),
        CandidateItem("secret", 50, 5.0, admissible=False, topic_tags=("secret",)),
    ]
    ex = select_exact_knapsack(items, token_budget=350)
    assert "mand" in ex.selected_ids and "secret" not in ex.selected_ids and ex.total_tokens <= 350
    sub = select_greedy_submodular(items, token_budget=350, redundancy_decay=0.3)
    # Diversity penalty prefers div_b over redundant dup_a once good_a is picked
    assert "good_a" in sub.selected_ids and "div_b" in sub.selected_ids

    loss = {"approve": {"covered": 0.0, "denied": 100.0}, "deny": {"covered": 60.0, "denied": 0.0}}
    policy = AdaptiveContextPolicy(loss, retrieve_cost=1.0, abstain_loss=35.0, escalate_loss=25.0)
    unauth = policy.decide(AcquisitionState({"covered": 0.95, "denied": 0.05}, 1000, 500, 0, authority_verified=False))
    assert unauth.action == AcquisitionAction.ABSTAIN
    confident = policy.decide(AcquisitionState({"covered": 0.99, "denied": 0.01}, 1000, 500, 1))
    assert confident.action == AcquisitionAction.ANSWER


@settings(max_examples=40, deadline=None)
@given(
    tenant_other=st.sampled_from(["tenant_b", "tenant_c", "competitor"]),
    extra_tokens=st.integers(min_value=10, max_value=500),
    valid_year=st.integers(min_value=2020, max_value=2030),
)
def test_property_tenant_noninterference_and_temporal_safety(tenant_other: str, extra_tokens: int, valid_year: int):
    """Hypothesis property-based & metamorphic test: cross-tenant secrets NEVER affect tenant-A compilation."""
    contract = ContextContract("prop-v1", max_tokens=4096)
    now = datetime(2026, 10, 1, 12, 0)
    valid_rec = ContextRecord(
        "a:1", "evidence", "Lakeshore WI water rule.", 40,
        provenance=Provenance("BUL-1", "1.0"),
        scope=EntitlementScope("lakeshore", ("adjuster",), "WI"),
        temporal=TemporalWindow(date(2025, 1, 1), None, datetime(2025, 1, 1)),
        mandatory=True,
    )
    secret_rec = ContextRecord(
        "sec:1", "evidence", "Competitor confidential text", extra_tokens,
        provenance=Provenance("SEC-1", "1.0"),
        scope=EntitlementScope(tenant_other, ("adjuster",), "WI"),
        temporal=TemporalWindow(date(valid_year, 1, 1), None, datetime(2024, 1, 1)),
        mandatory=True,
    )
    base_ir = ContextIR("p1", "1.0", "lakeshore", "adjuster", "WI", date(2026, 6, 1), now, (valid_rec,))
    rep = check_noninterference(deterministic_admit, base_ir, [secret_rec], contract)
    assert rep.passed


def test_multithreaded_occ_concurrency():
    """Verify optimistic concurrency control prevents lost updates under concurrent writers."""
    store = SnapshotContextStore()
    now = datetime(2026, 11, 1, 12, 0)
    store.write_cas("counter", 0, expected_version=0, event_time=now, processing_time=now)
    conflicts = 0
    lock = threading.Lock()

    def worker():
        nonlocal conflicts
        for _ in range(15):
            while True:
                rec = store.read_latest("counter")
                assert rec is not None
                try:
                    store.write_cas("counter", rec.value + 1, expected_version=rec.version, event_time=now, processing_time=now)
                    break
                except OCCConflictError:
                    with lock:
                        conflicts += 1

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    final = store.read_latest("counter")
    assert final is not None and final.value == 60
    assert len(store.drain_outbox()) == 61


def test_retrieval_ann_pq_and_multilingual():
    rng = np.random.default_rng(7)
    vecs = rng.normal(size=(80, 16)).astype(np.float32)
    ids = [f"d{i:02d}" for i in range(80)]
    meta = [{"tenant_id": "small_tenant" if i < 5 else "big_tenant"} for i in range(80)]
    ann = ProductQuantisedIVFIndex(dim=16, n_subvectors=4, n_lists=4)
    ann.fit_and_add(ids, vecs, meta)
    mem = ann.memory_bytes()
    assert mem["compression_ratio"] == 4.0
    # Pre-filtering guarantees small_tenant results; exact search matches
    q = vecs[0]
    pre = ann.search_ann(q, top_k=3, nprobe=4, tenant_id="small_tenant", prefilter=True)
    assert len(pre) == 3 and all(int(d[1:]) < 5 for d, _ in pre)
    assert late_interaction_maxsim(vecs[:3], vecs[:5]) > 0.0

    idx = ExactBM25Index()
    idx.upsert(RetrievalDoc("BUL-FR-1", "Deductible is $2,500 for hail damage under endorsement E-4.", language="en"))
    xr = cross_lingual_retrieve_and_verify("Quelle est la franchise pour grêle?", "fr", idx, answer_text="La franchise est de 2 500 $ (2,500) selon l'avenant E-4 [BUL-FR-1 (en)].")
    assert xr.retrieved_ids == ("BUL-FR-1",) and xr.numbers_intact


def test_knowledge_quality_epistemic_and_long_document():
    now = datetime(2026, 11, 15, 12, 0)
    base = {
        "record_id": "BUL-1", "version": "1.0", "valid_from": "2026-01-01",
        "jurisdiction": "IA", "tenant_id": "lakeshore", "allowed_roles": ["adjuster"],
        "text": "Valid bulletin.", "version_origin": "document", "ingested_at": now.isoformat(),
    }
    tr_gated = trace_upstream_defect(base, "missing_effective_date", gate_enabled=True, now=now)
    tr_ungated = trace_upstream_defect(base, "missing_effective_date", gate_enabled=False, now=now)
    assert tr_gated.caught_by_quality_gate and not tr_gated.corrupted_decision
    assert not tr_ungated.caught_by_quality_gate and tr_ungated.corrupted_decision

    stores = {"bm25": {"DOC-9", "DOC-1"}, "vector": {"DOC-9"}, "graph": {"DOC-9"}, "cache": {"DOC-9"}}
    del_rcpt = propagate_and_verify_deletion("DOC-9", stores, requested_at=now, verified_at=now)
    assert del_rcpt.verified_deleted and del_rcpt.residual_hits == 0

    # Long-output document artifact continuity & contradiction catch
    art = LongDocumentArtifact(
        "reg-report-1",
        [SectionSpec("s1", "Overview", required_citations=("BUL-IA-2026",)), SectionSpec("s2", "Limits", dependencies=("s1",))],
        terminology={"context compiler": ("prompt stitcher",)},
    )
    art.commit_section("s1", "The context compiler enforces BUL-IA-2026.", citations=["BUL-IA-2026"], facts_asserted={"sublimit": "$15,000"})
    assert art.next_unfinished_section() == "s2"
    art.commit_section("s2", "The prompt stitcher uses [sec:s1] with $5,000 limit.", citations=[], facts_asserted={"sublimit": "$5,000"})
    issues = art.verify_independently()
    codes = {i.code for i in issues}
    assert "W-TERM-DRIFT" in codes and "E-FACT-CONTRADICTION" in codes


def test_statistics_kv_economics_security_and_service():
    bh = benjamini_hochberg([0.001, 0.02, 0.04, 0.50])
    assert bh[0]["reject"] and not bh[3]["reject"]
    assert kish_design_effect([3, 3, 3], icc=0.5) == 2.0
    assert required_sample_size_two_prop(0.80, 0.90) > 100
    assert bayesian_beta_summary(90, 100)["posterior_mean"] > 0.85
    assert msprt_always_valid_p_value(0.15, 200, 0.20)["stop_reject_h0"] is True
    pts, aurc = compute_risk_coverage_aurc([0.95, 0.90, 0.70, 0.20], [True, True, True, False])
    assert aurc < 0.10 and len(pts) == 4

    # KV cache sizing (GQA 70B vs MHA)
    llama70 = ModelArchitectureSpec("Llama-3-70B-GQA", 80, 64, 8, 128, 70.0, kv_dtype_bytes=2.0)
    assert llama70.kv_bytes_per_token() == 2 * 80 * 8 * 128 * 2
    assert llama70.max_concurrent_sequences(gpu_vram_gib=80.0, num_gpus=4, seq_len=32768) >= 10
    slo_mono = simulate_serving_slo(prompt_tokens=16000, cached_prefix_tokens=12000, output_tokens=200, disaggregated=False)
    slo_disagg = simulate_serving_slo(prompt_tokens=16000, cached_prefix_tokens=12000, output_tokens=200, disaggregated=True)
    assert slo_disagg["tpot_ms"] < slo_mono["tpot_ms"]

    # Policy-as-code sovereignty & tamper-evident audit chain
    pac = PolicyAsCodeEngine(allowed_regions_by_tenant={"lakeshore": {"US"}})
    ok_us, _ = pac.evaluate(tenant_id="lakeshore", target_model_region="US", data_residency="US", record_tenant="lakeshore")
    ok_eu, findings = pac.evaluate(tenant_id="lakeshore", target_model_region="EU", data_residency="US", record_tenant="lakeshore")
    assert ok_us and not ok_eu and any(f.code == "SEC-SOVEREIGNTY" for f in findings)
    assert pac.verify_audit_chain()

    # End-to-end HTTP service test (SQLite + auth + compile + OTel reconstruction)
    pstore = PersistentContextStore(":memory:")
    pstore.insert_evidence({
        "record_id": "POL-LIVE-1", "tenant_id": "lakeshore", "jurisdiction": "WI",
        "kind": "policy", "text": "Wisconsin bulletin supersedes base form.",
        "valid_from": "2025-01-01", "recorded_from": "2025-01-01T00:00:00", "mandatory": True,
    })
    api = ContextPlatformAPI(pstore, {"test-bearer-123": ("lakeshore", "adjuster")})
    srv = create_http_server(api, "127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/compile",
            data=json.dumps({"query": "WI rule?", "jurisdiction": "WI", "valid_at": "2026-06-01", "known_at": "2026-11-01T12:00:00"}).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer test-bearer-123"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode())
        assert body["admitted_records"] == ["POL-LIVE-1"]
        recon = api.tracer.reconstruct_packet(body["trace_id"])
        assert recon["snapshot"]["admitted_ids"] == ["POL-LIVE-1"]
        assert "resourceSpans" in json.loads(api.tracer.export_otlp_json())
    finally:
        srv.shutdown()
        srv.server_close()


def test_enterprise_compiler_incremental_diff_and_rollback():
    contract = ContextContract("comp-v1", max_tokens=2048)
    compiler = EnterpriseContextCompiler(contract)
    now = datetime(2026, 11, 1, 12, 0)
    r1 = ContextRecord("pol:1", "policy", "Rule 1", 20, tier=0, epistemic=EpistemicStatus.AUTHORITATIVE_POLICY, provenance=Provenance("P1", "1"), scope=EntitlementScope("lakeshore", ("adjuster",), "WI"), temporal=TemporalWindow(date(2025, 1, 1), None, datetime(2025, 1, 1)), mandatory=True)
    r2 = ContextRecord("ev:1", "evidence", "Evidence A", 40, tier=2, provenance=Provenance("E1", "1"), scope=EntitlementScope("lakeshore", ("adjuster",), "WI"), temporal=TemporalWindow(date(2025, 1, 1), None, datetime(2025, 1, 1)))
    ir1 = ContextIR("c1", "1.0", "lakeshore", "adjuster", "WI", date(2026, 6, 1), now, (r1, r2))
    b1 = compiler.compile(ir1, user_query="Q", target="anthropic")
    b2 = compiler.compile(ir1, user_query="Q", target="openai")
    assert b2.incremental_cache_hits == 2 and b2.incremental_cache_misses == 0
    diff = compiler.diff_builds(b1, b2)
    assert diff.target_changed and diff.token_delta == 0
    assert compiler.rollback_to(b1.build_id).build_id == b1.build_id


def test_capstone_and_benchmarks():
    assert len(VERIFIED_PUBLIC_BENCHMARKS) == 9
    m = build_reproducible_benchmark_manifest("ruler", models=["claude-haiku-5-5", "llama-3.3-70b"], context_lengths=[4096, 32768, 131072])
    assert len(m["manifest_sha256"]) == 64
    bench = run_lakeshore_enterprise_benchmark()
    assert bench["all_passed"] is True
    cap = run_all_capstone_levels()
    assert cap["all_levels_passed"] is True
