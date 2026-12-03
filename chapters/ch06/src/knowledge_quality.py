"""Context Data Quality and Enterprise Knowledge Operations.

Treats source knowledge quality as a first-class engineering prerequisite:
- Source system registry, explicit knowledge ownership, and declarative DataContracts.
- Six measurable Knowledge Quality Objectives (KQOs): accuracy, completeness,
  freshness, authority_integrity, entitlement_sync, and deletion_compliance.
- Quarantine gate preventing malformed/stale/unauthorised upstream records from
  entering retrieval indexes or the context compiler.
- End-to-end deletion propagation and verifiable DeletionReceipt certificates.
- Controlled upstream defect injection and propagation tracer for Lakeshore.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Sequence


@dataclass(frozen=True)
class DataContract:
    source_id: str
    owner_team: str
    required_fields: tuple[str, ...] = ("record_id", "version", "valid_from", "jurisdiction", "tenant_id", "text")
    max_staleness_hours: float = 24.0
    allowed_origins: tuple[str, ...] = ("document", "database")
    require_entitlement_tag: bool = True
    schema_version: str = "1.0"


@dataclass(frozen=True)
class QualityAssessment:
    source_id: str
    total_records: int
    admitted_count: int
    quarantined_count: int
    completeness_rate: float
    freshness_rate: float
    authority_rate: float
    entitlement_sync_rate: float
    quarantine_reasons: dict[str, int]
    slo_met: bool


@dataclass(frozen=True)
class DeletionReceipt:
    record_id: str
    requested_at: str
    verified_at: str
    stores_checked: tuple[str, ...]
    residual_hits: int
    verified_deleted: bool
    receipt_hash: str


class KnowledgeQualityGate:
    """Validates upstream source records against DataContracts and quarantines defects."""

    def __init__(self, contracts: Sequence[DataContract]) -> None:
        self.contracts = {c.source_id: c for c in contracts}
        self.quarantine: list[tuple[dict[str, Any], list[str]]] = []

    def ingest_batch(
        self,
        source_id: str,
        records: Sequence[dict[str, Any]],
        *,
        now: datetime,
        min_quality_slo: float = 0.95,
    ) -> tuple[list[dict[str, Any]], QualityAssessment]:
        contract = self.contracts[source_id]
        admitted: list[dict[str, Any]] = []
        reasons: dict[str, int] = {}
        complete_ok = fresh_ok = auth_ok = ent_ok = 0

        for rec in records:
            errs: list[str] = []
            missing = [f for f in contract.required_fields if not rec.get(f)]
            if not missing:
                complete_ok += 1
            else:
                errs.append(f"missing_fields:{','.join(missing)}")

            ingested_raw = rec.get("ingested_at")
            if ingested_raw:
                ts = datetime.fromisoformat(str(ingested_raw))
                if now - ts <= timedelta(hours=contract.max_staleness_hours):
                    fresh_ok += 1
                else:
                    errs.append("stale_record")
            else:
                errs.append("missing_ingested_at")

            origin = str(rec.get("version_origin", ""))
            if origin in contract.allowed_origins:
                auth_ok += 1
            else:
                errs.append(f"bad_origin:{origin or 'none'}")

            if not contract.require_entitlement_tag or (rec.get("tenant_id") and rec.get("allowed_roles")):
                ent_ok += 1
            else:
                errs.append("missing_entitlement")

            if errs:
                self.quarantine.append((rec, errs))
                for e in errs:
                    key = e.split(":")[0]
                    reasons[key] = reasons.get(key, 0) + 1
            else:
                admitted.append(rec)

        n = max(1, len(records))
        comp = complete_ok / n
        fresh = fresh_ok / n
        auth = auth_ok / n
        ent = ent_ok / n
        slo_met = min(comp, fresh, auth, ent) >= min_quality_slo
        return admitted, QualityAssessment(
            source_id=source_id,
            total_records=len(records),
            admitted_count=len(admitted),
            quarantined_count=len(records) - len(admitted),
            completeness_rate=round(comp, 4),
            freshness_rate=round(fresh, 4),
            authority_rate=round(auth, 4),
            entitlement_sync_rate=round(ent, 4),
            quarantine_reasons=reasons,
            slo_met=slo_met,
        )


def propagate_and_verify_deletion(
    record_id: str,
    stores: dict[str, set[str]],
    *,
    requested_at: datetime,
    verified_at: datetime,
) -> DeletionReceipt:
    """Propagate deletion across lexical, vector, graph, memory, and cache stores and verify 0 residuals."""
    for store_records in stores.values():
        store_records.discard(record_id)
    residuals = sum(1 for store_records in stores.values() if record_id in store_records)
    stores_checked = tuple(sorted(stores.keys()))
    payload = {
        "record_id": record_id,
        "requested_at": requested_at.isoformat(),
        "verified_at": verified_at.isoformat(),
        "stores_checked": list(stores_checked),
        "residual_hits": residuals,
    }
    h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return DeletionReceipt(
        record_id=record_id,
        requested_at=requested_at.isoformat(),
        verified_at=verified_at.isoformat(),
        stores_checked=stores_checked,
        residual_hits=residuals,
        verified_deleted=(residuals == 0),
        receipt_hash=h,
    )


@dataclass(frozen=True)
class DefectTrace:
    defect_type: str
    stage_injected: str
    caught_by_quality_gate: bool
    reached_retrieval: bool
    reached_compiler: bool
    corrupted_decision: bool
    diagnostic: str


def trace_upstream_defect(
    base_record: dict[str, Any],
    defect_type: str,
    *,
    gate_enabled: bool,
    now: datetime,
) -> DefectTrace:
    """Inject a controlled upstream knowledge defect and trace its propagation through Lakeshore."""
    mutated = dict(base_record)
    if defect_type == "missing_effective_date":
        mutated["valid_from"] = ""
    elif defect_type == "file_mtime_spoofed_version":
        mutated["version_origin"] = "file-mtime"
    elif defect_type == "stale_entitlement_drift":
        mutated["allowed_roles"] = []
    elif defect_type == "stale_ingestion_lag":
        mutated["ingested_at"] = (now - timedelta(hours=96)).isoformat()
    else:
        raise ValueError(f"Unknown defect type: {defect_type}")

    contract = DataContract(source_id="lakeshore-bulletins", owner_team="Underwriting Ops")
    gate = KnowledgeQualityGate([contract])
    if gate_enabled:
        admitted, _ = gate.ingest_batch("lakeshore-bulletins", [mutated], now=now)
        caught = len(admitted) == 0
    else:
        admitted = [mutated]
        caught = False

    reached_ret = len(admitted) > 0
    # Compiler catches file-mtime origin if provenance guard is active, but missing dates / stale lag corrupt decisions
    reached_comp = reached_ret and mutated.get("version_origin") == "document"
    corrupted = reached_ret and defect_type in ("missing_effective_date", "stale_entitlement_drift", "stale_ingestion_lag")
    return DefectTrace(
        defect_type=defect_type,
        stage_injected="source_connector",
        caught_by_quality_gate=caught,
        reached_retrieval=reached_ret,
        reached_compiler=reached_comp,
        corrupted_decision=corrupted,
        diagnostic=(
            f"Defect {defect_type} quarantined before indexing"
            if caught
            else f"Defect {defect_type} bypassed ingestion (reached_retrieval={reached_ret}, corrupted={corrupted})"
        ),
    )
