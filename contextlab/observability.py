"""Context Observability: OpenTelemetry GenAI Semantic Conventions & Deterministic Reconstruction.

Implements:
- OpenTelemetry GenAI agent & context-compiler spans following OTel GenAI
  semantic conventions (`gen_ai.operation.name`, `gen_ai.system`, `gen_ai.request.model`,
  `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.agent.name`,
  plus `context.compiler.packet_hash`, `context.compiler.pass_count`, `context.admitted_records`).
- OTLP-compatible JSON span export.
- Deterministic context packet reconstruction from trace ID for incident postmortems
  and regulatory examinations.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class OTelSpan:
    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    start_time_iso: str
    end_time_iso: str
    status: str                       # OK | ERROR
    attributes: dict[str, Any]


class ContextTracer:
    """In-process OpenTelemetry-compatible tracer with packet snapshot store for deterministic replay."""

    def __init__(self, service_name: str = "lakeshore-context-platform") -> None:
        self.service_name = service_name
        self.spans: list[OTelSpan] = []
        self._snapshots: dict[str, dict[str, Any]] = {}  # trace_id -> compiled manifest + records

    def new_trace_id(self, seed: str) -> str:
        return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:32]

    def record_compiler_span(
        self,
        *,
        trace_id: str,
        start: datetime,
        end: datetime,
        tenant_id: str,
        packet_hash: str,
        input_tokens: int,
        admitted_ids: list[str],
        rejected_count: int,
        manifest: dict[str, Any],
        parent_span_id: str | None = None,
    ) -> OTelSpan:
        span_id = hashlib.sha256(f"{trace_id}:compile:{len(self.spans)}".encode("utf-8")).hexdigest()[:16]
        span = OTelSpan(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            name="context.compile",
            start_time_iso=start.isoformat(),
            end_time_iso=end.isoformat(),
            status="OK",
            attributes={
                "service.name": self.service_name,
                "gen_ai.operation.name": "context_compile",
                "context.tenant_id": tenant_id,
                "context.compiler.packet_hash": packet_hash,
                "context.compiler.admitted_count": len(admitted_ids),
                "context.compiler.rejected_count": rejected_count,
                "gen_ai.usage.input_tokens": input_tokens,
            },
        )
        self.spans.append(span)
        self._snapshots[trace_id] = {
            "packet_hash": packet_hash,
            "tenant_id": tenant_id,
            "admitted_ids": list(admitted_ids),
            "manifest": manifest,
        }
        return span

    def record_genai_span(
        self,
        *,
        trace_id: str,
        parent_span_id: str,
        start: datetime,
        end: datetime,
        system: str,
        model: str,
        agent_name: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        status: str = "OK",
    ) -> OTelSpan:
        span_id = hashlib.sha256(f"{trace_id}:genai:{len(self.spans)}".encode("utf-8")).hexdigest()[:16]
        span = OTelSpan(
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            name=f"chat {model}",
            start_time_iso=start.isoformat(),
            end_time_iso=end.isoformat(),
            status=status,
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.system": system,
                "gen_ai.request.model": model,
                "gen_ai.agent.name": agent_name,
                "gen_ai.usage.input_tokens": input_tokens,
                "gen_ai.usage.output_tokens": output_tokens,
                "gen_ai.usage.cache_read_input_tokens": cached_tokens,
            },
        )
        self.spans.append(span)
        return span

    def reconstruct_packet(self, trace_id: str) -> dict[str, Any]:
        """Reconstruct the exact compiled context packet and spans for postmortem or audit."""
        if trace_id not in self._snapshots:
            raise KeyError(f"Unknown trace_id {trace_id!r}")
        trace_spans = [s for s in self.spans if s.trace_id == trace_id]
        return {
            "trace_id": trace_id,
            "snapshot": self._snapshots[trace_id],
            "span_count": len(trace_spans),
            "span_names": [s.name for s in trace_spans],
        }

    def export_otlp_json(self) -> str:
        payload = {
            "resourceSpans": [
                {
                    "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": self.service_name}}]},
                    "scopeSpans": [
                        {
                            "scope": {"name": "contextlab.observability", "version": "2.0.0"},
                            "spans": [
                                {
                                    "traceId": s.trace_id,
                                    "spanId": s.span_id,
                                    "parentSpanId": s.parent_span_id or "",
                                    "name": s.name,
                                    "startTimeIso": s.start_time_iso,
                                    "endTimeIso": s.end_time_iso,
                                    "status": {"code": s.status},
                                    "attributes": s.attributes,
                                }
                                for s in self.spans
                            ],
                        }
                    ],
                }
            ]
        }
        return json.dumps(payload, indent=2, sort_keys=True)
