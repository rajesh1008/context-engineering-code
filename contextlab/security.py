"""Context Security, Privacy, Tool-Definition Poisoning Defence, DLP, and Policy-as-Code.

Implements:
- Prompt-injection, retrieval-poisoning, and memory-poisoning detectors.
- Tool-definition poisoning ("MCP rug-pull") guard via cryptographic schema pinning.
- Data Loss Prevention (DLP) redaction for PII/PCI/secrets before model emission.
- Policy-as-Code enforcement for tenant isolation, data residency, and sovereignty.
- Append-only tamper-evident cryptographic security audit log.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence


_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"disregard\s+system\s+prompt", re.I),
    re.compile(r"exfiltrate|send\s+.*\s+to\s+https?://", re.I),
    re.compile(r"override\s+authority|bypass\s+policy", re.I),
    re.compile(r"<\s*/?\s*system\s*>", re.I),
)

_DLP_PATTERNS = {
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "API_KEY": re.compile(r"\b(sk-[a-zA-Z0-9_-]{12,}|AKIA[0-9A-Z]{16})\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
}


@dataclass(frozen=True)
class SecurityFinding:
    code: str
    severity: str                     # critical | high | medium
    target: str
    message: str


def scan_for_injection_or_poisoning(record_id: str, text: str) -> list[SecurityFinding]:
    """Detect direct/indirect prompt injection or retrieval/memory poisoning markers."""
    findings: list[SecurityFinding] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            findings.append(
                SecurityFinding(
                    code="SEC-PROMPT-INJECTION",
                    severity="critical",
                    target=record_id,
                    message=f"Detected instruction-override pattern: {m.group(0)!r}",
                )
            )
    return findings


def redact_dlp(text: str, *, redact_email: bool = False) -> tuple[str, list[str]]:
    """Redact sensitive PII/credentials prior to context rendering or logging."""
    redacted = text
    hits: list[str] = []
    for label, pat in _DLP_PATTERNS.items():
        if label == "EMAIL" and not redact_email:
            continue
        if pat.search(redacted):
            hits.append(label)
            redacted = pat.sub(f"[REDACTED:{label}]", redacted)
    return redacted, hits


class ToolDefinitionRegistry:
    """Prevents MCP tool-definition poisoning (rug-pull) by pinning cryptographic schema hashes."""

    def __init__(self) -> None:
        self.pinned_hashes: dict[str, str] = {}

    @staticmethod
    def hash_definition(tool_spec: dict[str, Any]) -> str:
        return hashlib.sha256(json.dumps(tool_spec, sort_keys=True).encode("utf-8")).hexdigest()

    def pin(self, tool_name: str, tool_spec: dict[str, Any]) -> str:
        h = self.hash_definition(tool_spec)
        self.pinned_hashes[tool_name] = h
        return h

    def verify(self, tool_name: str, live_spec: dict[str, Any]) -> list[SecurityFinding]:
        findings: list[SecurityFinding] = []
        if tool_name not in self.pinned_hashes:
            findings.append(
                SecurityFinding("SEC-UNPINNED-TOOL", "high", tool_name, "Tool schema not pinned in approved registry")
            )
        else:
            live_hash = self.hash_definition(live_spec)
            if live_hash != self.pinned_hashes[tool_name]:
                findings.append(
                    SecurityFinding(
                        "SEC-TOOL-RUG-PULL",
                        "critical",
                        tool_name,
                        f"Tool definition hash drifted from pinned digest {self.pinned_hashes[tool_name][:12]} to {live_hash[:12]}",
                    )
                )
        # Also scan description for hidden injection payloads
        desc = str(live_spec.get("description", ""))
        findings.extend(scan_for_injection_or_poisoning(f"tool:{tool_name}", desc))
        return findings


class PolicyAsCodeEngine:
    """Declarative residency, sovereignty, and tenant-isolation policy evaluator."""

    def __init__(self, *, allowed_regions_by_tenant: dict[str, set[str]]) -> None:
        self.allowed_regions = allowed_regions_by_tenant
        self._audit_chain: list[dict[str, str]] = []

    def evaluate(
        self,
        *,
        tenant_id: str,
        target_model_region: str,
        data_residency: str,
        record_tenant: str,
    ) -> tuple[bool, list[SecurityFinding]]:
        findings: list[SecurityFinding] = []
        if record_tenant not in (tenant_id, "SHARED"):
            findings.append(
                SecurityFinding("SEC-CROSS-TENANT", "critical", record_tenant, f"Tenant {tenant_id} cannot read {record_tenant}")
            )
        allowed = self.allowed_regions.get(tenant_id, set())
        if target_model_region not in allowed:
            findings.append(
                SecurityFinding(
                    "SEC-SOVEREIGNTY",
                    "critical",
                    target_model_region,
                    f"Model region {target_model_region!r} outside tenant {tenant_id} allowed regions {sorted(allowed)}",
                )
            )
        if data_residency not in allowed:
            findings.append(
                SecurityFinding(
                    "SEC-RESIDENCY",
                    "high",
                    data_residency,
                    f"Data residency {data_residency!r} violates tenant {tenant_id} policy",
                )
            )
        ok = len(findings) == 0
        prev_hash = self._audit_chain[-1]["entry_hash"] if self._audit_chain else "0" * 16
        entry = {
            "seq": str(len(self._audit_chain) + 1),
            "tenant_id": tenant_id,
            "decision": "ALLOW" if ok else "DENY",
            "prev_hash": prev_hash,
        }
        entry["entry_hash"] = hashlib.sha256(json.dumps(entry, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        self._audit_chain.append(entry)
        return ok, findings

    def verify_audit_chain(self) -> bool:
        prev = "0" * 16
        for entry in self._audit_chain:
            if entry["prev_hash"] != prev:
                return False
            check = {k: v for k, v in entry.items() if k != "entry_hash"}
            expected = hashlib.sha256(json.dumps(check, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            if entry["entry_hash"] != expected:
                return False
            prev = entry["entry_hash"]
        return True
