"""Distributed Context Consistency, Durable Execution, and Executable Agent Harnesses.

Implements:
- MVCC Snapshot Isolation (`SnapshotContextStore`) for consistent multi-source reads.
- Optimistic Concurrency Control (`OCCConflictError`, compare-and-set versioned writes).
- Event-time vs processing-time watermarks (`EventTimeWatermarkTracker`).
- Transactional Outbox + Saga compensation ledger (`TransactionalOutbox`, `SagaCoordinator`).
- Durable Execution engine (`DurableWorkflowRunner`) with checkpointing, deterministic
  replay, and idempotency keys surviving crashes mid-workflow.
- Context-focused Agent Harness (`AgentHarness`) with task manifests, session resets,
  context forking, independent verification context, and false-completion gates.
"""
from __future__ import annotations

import copy
import hashlib
import json
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Sequence


class OCCConflictError(RuntimeError):
    """Raised when a versioned write fails optimistic concurrency compare-and-set."""


@dataclass(frozen=True)
class VersionedRecord:
    key: str
    value: Any
    version: int
    tx_id: int
    event_time: datetime
    processing_time: datetime


@dataclass(frozen=True)
class OutboxEvent:
    event_id: str
    tx_id: int
    aggregate_key: str
    event_type: str
    payload: dict[str, Any]
    published: bool = False


class SnapshotContextStore:
    """Thread-safe MVCC store providing snapshot isolation, OCC CAS writes, and transactional outbox."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tx_seq: int = 0
        self._history: dict[str, list[VersionedRecord]] = {}
        self.outbox: list[OutboxEvent] = []

    def current_tx(self) -> int:
        with self._lock:
            return self._tx_seq

    def begin_snapshot(self) -> int:
        """Pin a read snapshot watermark; all reads at this snapshot see a consistent cut."""
        with self._lock:
            return self._tx_seq

    def read_at_snapshot(self, key: str, snapshot_tx: int) -> VersionedRecord | None:
        with self._lock:
            versions = self._history.get(key, [])
            visible = [v for v in versions if v.tx_id <= snapshot_tx]
            return visible[-1] if visible else None

    def read_latest(self, key: str) -> VersionedRecord | None:
        with self._lock:
            versions = self._history.get(key, [])
            return versions[-1] if versions else None

    def write_cas(
        self,
        key: str,
        value: Any,
        *,
        expected_version: int,
        event_time: datetime,
        processing_time: datetime,
        emit_event_type: str = "context.record.updated",
    ) -> VersionedRecord:
        """Atomically write a new version if current version == expected_version, plus outbox event."""
        with self._lock:
            versions = self._history.get(key, [])
            cur_ver = versions[-1].version if versions else 0
            if cur_ver != expected_version:
                raise OCCConflictError(
                    f"CAS conflict on {key!r}: expected version {expected_version}, actual {cur_ver}"
                )
            self._tx_seq += 1
            rec = VersionedRecord(
                key=key,
                value=copy.deepcopy(value),
                version=cur_ver + 1,
                tx_id=self._tx_seq,
                event_time=event_time,
                processing_time=processing_time,
            )
            self._history.setdefault(key, []).append(rec)
            self.outbox.append(
                OutboxEvent(
                    event_id=f"evt-{self._tx_seq:06d}",
                    tx_id=self._tx_seq,
                    aggregate_key=key,
                    event_type=emit_event_type,
                    payload={"key": key, "version": rec.version, "tx_id": rec.tx_id},
                    published=False,
                )
            )
            return rec

    def drain_outbox(self) -> list[OutboxEvent]:
        """Relay unpublished outbox events atomically (idempotent relay pattern)."""
        with self._lock:
            pending = [e for e in self.outbox if not e.published]
            self.outbox = [
                OutboxEvent(e.event_id, e.tx_id, e.aggregate_key, e.event_type, e.payload, True)
                for e in self.outbox
            ]
            return pending


class EventTimeWatermarkTracker:
    """Tracks event-time vs processing-time lag and flags late-arriving evidence beyond allowed lateness."""

    def __init__(self, allowed_lateness_seconds: float = 300.0) -> None:
        self.allowed_lateness_seconds = allowed_lateness_seconds
        self.max_event_time: datetime | None = None
        self.watermark: datetime | None = None
        self.late_events: list[dict[str, Any]] = []

    def observe(self, event_id: str, event_time: datetime, processing_time: datetime) -> dict[str, Any]:
        is_late = self.watermark is not None and event_time < self.watermark
        if self.max_event_time is None or event_time > self.max_event_time:
            self.max_event_time = event_time
            from datetime import timedelta
            self.watermark = self.max_event_time - timedelta(seconds=self.allowed_lateness_seconds)
        lag_s = max(0.0, (processing_time - event_time).total_seconds())
        info = {
            "event_id": event_id,
            "event_time": event_time.isoformat(),
            "processing_time": processing_time.isoformat(),
            "lag_seconds": round(lag_s, 3),
            "watermark": self.watermark.isoformat() if self.watermark else "",
            "is_late": is_late,
        }
        if is_late:
            self.late_events.append(info)
        return info


# ---------------------------------------------------------------------------
# Saga Compensating Transactions & Durable Checkpoint / Replay Engine
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SagaStep:
    name: str
    execute: Callable[[dict[str, Any]], Any]
    compensate: Callable[[dict[str, Any]], Any]


class SagaCoordinator:
    """Executes multi-step external side effects with automatic reverse compensation on partial failure."""

    def run(self, steps: Sequence[SagaStep], state: dict[str, Any]) -> dict[str, Any]:
        completed: list[SagaStep] = []
        compensated: list[str] = []
        try:
            for step in steps:
                step.execute(state)
                completed.append(step)
            return {"status": "committed", "completed": [s.name for s in completed], "compensated": []}
        except Exception as exc:
            for step in reversed(completed):
                step.compensate(state)
                compensated.append(step.name)
            return {
                "status": "compensated",
                "failed_error": str(exc),
                "completed_before_failure": [s.name for s in completed],
                "compensated": compensated,
            }


@dataclass
class DurableCheckpoint:
    workflow_id: str
    step_outputs: dict[str, Any] = field(default_factory=dict)
    idempotency_keys: set[str] = field(default_factory=set)
    replayed_steps: list[str] = field(default_factory=list)
    executed_steps: list[str] = field(default_factory=list)


class DurableWorkflowRunner:
    """Checkpoint-and-replay durable execution runtime preventing duplicate side effects on recovery."""

    def __init__(self) -> None:
        self.checkpoints: dict[str, DurableCheckpoint] = {}

    def run_step(
        self,
        workflow_id: str,
        step_name: str,
        idempotency_key: str,
        fn: Callable[[], Any],
    ) -> Any:
        cp = self.checkpoints.setdefault(workflow_id, DurableCheckpoint(workflow_id=workflow_id))
        if idempotency_key in cp.idempotency_keys:
            cp.replayed_steps.append(step_name)
            return copy.deepcopy(cp.step_outputs[step_name])
        result = fn()
        cp.step_outputs[step_name] = copy.deepcopy(result)
        cp.idempotency_keys.add(idempotency_key)
        cp.executed_steps.append(step_name)
        return result


# ---------------------------------------------------------------------------
# Executable Context-Focused Agent Harness (Resets, Forking, Independent Verifier)
# ---------------------------------------------------------------------------

@dataclass
class TaskItem:
    task_id: str
    description: str
    status: str = "pending"           # pending | in_progress | candidate_done | verified_done | failed
    evidence_refs: list[str] = field(default_factory=list)
    verifier_notes: str = ""


class AgentHarness:
    """Long-horizon agent harness with session resets, context forking, and false-completion prevention.

    Prevents a worker agent from self-certifying completion: every task transition
    from `candidate_done` to `verified_done` requires an independent verifier context
    evaluating fresh evidence against an explicit completion predicate.
    """

    def __init__(self, harness_id: str, tasks: Sequence[TaskItem]) -> None:
        self.harness_id = harness_id
        self.tasks: dict[str, TaskItem] = {t.task_id: copy.deepcopy(t) for t in tasks}
        self.progress_log: list[dict[str, Any]] = []
        self.session_number: int = 1

    def bootstrap_packet(self) -> dict[str, Any]:
        """Minimal clean context constructed after a session reset (never copies stale working scratchpad)."""
        return {
            "harness_id": self.harness_id,
            "session": self.session_number,
            "pending_tasks": [t.task_id for t in self.tasks.values() if t.status != "verified_done"],
            "verified_tasks": [t.task_id for t in self.tasks.values() if t.status == "verified_done"],
            "recent_progress": self.progress_log[-5:],
        }

    def reset_session(self, reason: str) -> dict[str, Any]:
        self.session_number += 1
        self.progress_log.append({"event": "session_reset", "session": self.session_number, "reason": reason})
        return self.bootstrap_packet()

    def fork_verifier_context(self, task_id: str, artifact_payload: dict[str, Any]) -> dict[str, Any]:
        """Create an isolated verification context stripped of worker self-justification."""
        t = self.tasks[task_id]
        return {
            "mode": "independent_verifier",
            "task_id": task_id,
            "requirements": t.description,
            "artifact": copy.deepcopy(artifact_payload),
            "worker_chain_of_thought_included": False,
        }

    def submit_and_verify(
        self,
        task_id: str,
        artifact_payload: dict[str, Any],
        verifier_fn: Callable[[dict[str, Any]], tuple[bool, str]],
    ) -> bool:
        """Gate completion behind independent verification to prevent false completion."""
        t = self.tasks[task_id]
        t.status = "candidate_done"
        forked = self.fork_verifier_context(task_id, artifact_payload)
        ok, notes = verifier_fn(forked)
        t.verifier_notes = notes
        if ok:
            t.status = "verified_done"
            t.evidence_refs = list(artifact_payload.get("evidence_refs", []))
            self.progress_log.append({"event": "verified_done", "task_id": task_id, "notes": notes})
            return True
        t.status = "failed"
        self.progress_log.append({"event": "false_completion_blocked", "task_id": task_id, "notes": notes})
        return False

    def manifest_hash(self) -> str:
        snap = {
            "harness_id": self.harness_id,
            "session": self.session_number,
            "tasks": {k: {"status": v.status, "evidence_refs": v.evidence_refs} for k, v in sorted(self.tasks.items())},
        }
        return hashlib.sha256(json.dumps(snap, sort_keys=True).encode("utf-8")).hexdigest()[:16]
