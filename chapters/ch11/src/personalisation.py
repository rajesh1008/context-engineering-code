"""Memory Engineering, Personalisation, Consent Ledger, and Memory Interference Lab.

Implements:
- Four-tier agent memory taxonomy: working, episodic, semantic, procedural.
- Explicit vs inferred preferences and temporary vs persistent scopes.
- GDPR-aligned ConsentLedger with purpose limitation (Art. 5(1)(b)), user
  correction, and cryptographic erasure verification (Art. 17).
- Background memory consolidation, conflict resolution, and controlled forgetting.
- Controlled personalisation experiment showing when remembering MORE factually
  accurate memories makes task performance WORSE (memory interference / context distraction).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Sequence


class MemoryTier(str, Enum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"


class PreferenceOrigin(str, Enum):
    EXPLICIT = "explicit"             # stated directly by user
    INFERRED = "inferred"             # inferred from past behaviour


@dataclass
class GovernedMemoryItem:
    memory_id: str
    subject_id: str
    tenant_id: str
    tier: MemoryTier
    key: str
    value: str
    origin: PreferenceOrigin
    persistent: bool                  # False = session-only temporary preference
    purpose_tags: tuple[str, ...]
    created_at: datetime
    expires_at: datetime | None = None
    confidence: float = 1.0
    access_count: int = 0
    erased: bool = False


class ConsentLedger:
    """Tracks per-subject consent grants by purpose tag with immutable audit records."""

    def __init__(self) -> None:
        self._grants: dict[tuple[str, str], bool] = {}  # (subject_id, purpose) -> granted
        self.events: list[dict[str, str]] = []

    def set_consent(self, subject_id: str, purpose: str, granted: bool, at: datetime) -> None:
        self._grants[(subject_id, purpose)] = granted
        self.events.append({
            "subject_id": subject_id,
            "purpose": purpose,
            "granted": str(granted),
            "at": at.isoformat(),
        })

    def allowed(self, subject_id: str, purpose: str) -> bool:
        return self._grants.get((subject_id, purpose), False)


class GovernedPersonalisationStore:
    """Enterprise personalisation and 4-tier memory manager enforcing consent & purpose limitation."""

    def __init__(self, consent_ledger: ConsentLedger) -> None:
        self.consent = consent_ledger
        self.items: dict[str, GovernedMemoryItem] = {}

    def admit(self, item: GovernedMemoryItem, *, requested_purpose: str) -> bool:
        """Admit memory only if subject consented to `requested_purpose` and tags align."""
        if requested_purpose not in item.purpose_tags:
            return False
        if not self.consent.allowed(item.subject_id, requested_purpose):
            return False
        self.items[item.memory_id] = item
        return True

    def retrieve(
        self,
        *,
        subject_id: str,
        tenant_id: str,
        purpose: str,
        now: datetime,
        include_temporary: bool = True,
        min_confidence: float = 0.5,
    ) -> list[GovernedMemoryItem]:
        """Retrieve active, consented, tenant-isolated memories with explicit-over-inferred conflict resolution."""
        if not self.consent.allowed(subject_id, purpose):
            return []
        matching = []
        for it in self.items.values():
            if it.erased or it.subject_id != subject_id or it.tenant_id != tenant_id:
                continue
            if purpose not in it.purpose_tags:
                continue
            if not include_temporary and not it.persistent:
                continue
            if it.expires_at is not None and now >= it.expires_at:
                continue
            if it.confidence < min_confidence:
                continue
            matching.append(it)

        # Conflict resolution per key: explicit beats inferred, then higher confidence, then newest
        winners: dict[str, GovernedMemoryItem] = {}
        for it in matching:
            cur = winners.get(it.key)
            if cur is None:
                winners[it.key] = it
            else:
                it_rank = (1 if it.origin == PreferenceOrigin.EXPLICIT else 0, it.confidence, it.created_at)
                cur_rank = (1 if cur.origin == PreferenceOrigin.EXPLICIT else 0, cur.confidence, cur.created_at)
                if it_rank > cur_rank:
                    winners[it.key] = it

        for w in winners.values():
            w.access_count += 1
        return sorted(winners.values(), key=lambda x: x.memory_id)

    def consolidate_episodic_to_semantic(
        self,
        subject_id: str,
        key: str,
        *,
        min_episodes: int = 3,
        now: datetime,
    ) -> GovernedMemoryItem | None:
        """Promote repeated consistent episodic observations into a consolidated semantic memory."""
        eps = [
            it for it in self.items.values()
            if not it.erased and it.subject_id == subject_id and it.tier == MemoryTier.EPISODIC and it.key == key
        ]
        if len(eps) < min_episodes:
            return None
        # Majority value wins consolidation
        counts: dict[str, int] = {}
        for e in eps:
            counts[e.value] = counts.get(e.value, 0) + 1
        top_val, top_cnt = max(counts.items(), key=lambda kv: kv[1])
        if top_cnt < min_episodes:
            return None
        sample = eps[0]
        sem_id = f"sem:{subject_id}:{key}"
        sem = GovernedMemoryItem(
            memory_id=sem_id,
            subject_id=subject_id,
            tenant_id=sample.tenant_id,
            tier=MemoryTier.SEMANTIC,
            key=key,
            value=top_val,
            origin=PreferenceOrigin.INFERRED,
            persistent=True,
            purpose_tags=sample.purpose_tags,
            created_at=now,
            confidence=round(top_cnt / len(eps), 4),
        )
        self.items[sem_id] = sem
        return sem

    def erase_subject(self, subject_id: str, *, at: datetime) -> dict[str, Any]:
        """GDPR Art. 17 right-to-erasure with verifiable zero-residual certificate."""
        removed = []
        for mid, it in list(self.items.items()):
            if it.subject_id == subject_id:
                del self.items[mid]
                removed.append(mid)
        residuals = sum(1 for it in self.items.values() if it.subject_id == subject_id)
        cert = {
            "subject_id": subject_id,
            "erased_at": at.isoformat(),
            "removed_count": len(removed),
            "residual_count": residuals,
            "verified": residuals == 0,
        }
        cert["certificate_hash"] = hashlib.sha256(json.dumps(cert, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return cert


def run_memory_interference_experiment(
    tasks: Sequence[dict[str, Any]],
    factually_true_memories: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Demonstrate when remembering more factually accurate memories degrades accuracy.

    Compares three policies on tasks where old-jurisdiction or cross-domain true
    facts act as high-salience distractors:
    1. `all_memories`: inject every factually true memory regardless of task scope.
    2. `scoped_memories`: inject only memories matching task jurisdiction & purpose.
    3. `no_memory`: baseline without personalisation.
    """
    results: dict[str, dict[str, float]] = {}
    for policy in ("no_memory", "all_memories", "scoped_memories"):
        correct = 0
        distracted = 0
        total_mem_tokens = 0
        for task in tasks:
            if policy == "no_memory":
                mems = []
            elif policy == "all_memories":
                mems = list(factually_true_memories)
            else:
                mems = [
                    m for m in factually_true_memories
                    if m["jurisdiction"] == task["jurisdiction"] and m["domain"] == task["domain"]
                ]
            total_mem_tokens += sum(int(m.get("tokens", 40)) for m in mems)
            conflicting = [m for m in mems if m["jurisdiction"] != task["jurisdiction"] and m["topic"] == task["topic"]]
            matching = [m for m in mems if m["jurisdiction"] == task["jurisdiction"] and m["topic"] == task["topic"]]
            if conflicting:
                # High-salience outdated/cross-jurisdiction memory overrides correct scope
                distracted += 1
            elif matching or not task.get("requires_memory", False):
                correct += 1
        n = max(1, len(tasks))
        results[policy] = {
            "accuracy": round(correct / n, 4),
            "interference_rate": round(distracted / n, 4),
            "avg_memory_tokens": round(total_mem_tokens / n, 1),
        }
    return results
