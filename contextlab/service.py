"""Deployable Multitenant Context Platform Service (SQLite Persistent Store + HTTP API + OTel).

Zero external web-framework dependency (uses Python stdlib `http.server` + `sqlite3`),
so it runs cleanly in CI, Docker, or local development with full persistence, bearer
token authentication, tenant isolation, context compilation, and OTel tracing.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from contextlab.compiler.enterprise import EnterpriseContextCompiler
from contextlab.constraints import ContextContract
from contextlab.ir import ContextIR, ContextRecord, EntitlementScope, EpistemicStatus, Provenance, TemporalWindow
from contextlab.observability import ContextTracer


class PersistentContextStore:
    """SQLite-backed bitemporal evidence & build-manifest store for the Context Platform."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS evidence_records (
                record_id TEXT NOT NULL,
                version TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                jurisdiction TEXT NOT NULL,
                allowed_roles TEXT NOT NULL,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                tokens INTEGER NOT NULL,
                mandatory INTEGER NOT NULL DEFAULT 0,
                valid_from TEXT,
                valid_to TEXT,
                recorded_from TEXT NOT NULL,
                recorded_to TEXT,
                source_origin TEXT NOT NULL DEFAULT 'document',
                PRIMARY KEY (record_id, version, recorded_from)
            );
            CREATE TABLE IF NOT EXISTS build_manifests (
                build_id TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL,
                target TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL,
                manifest_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
        """)
        self.conn.commit()

    def insert_evidence(self, row: dict[str, Any]) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO evidence_records
               (record_id, version, tenant_id, jurisdiction, allowed_roles, kind, text, tokens,
                mandatory, valid_from, valid_to, recorded_from, recorded_to, source_origin)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                row["record_id"],
                row.get("version", "1.0"),
                row["tenant_id"],
                row.get("jurisdiction", "ALL"),
                ",".join(row.get("allowed_roles", ["adjuster"])),
                row.get("kind", "evidence"),
                row["text"],
                int(row.get("tokens", max(8, len(row["text"].split()) * 2))),
                int(bool(row.get("mandatory", False))),
                row.get("valid_from"),
                row.get("valid_to"),
                row["recorded_from"],
                row.get("recorded_to"),
                row.get("source_origin", "document"),
            ),
        )
        self.conn.commit()

    def load_records_for_tenant(self, tenant_id: str) -> list[ContextRecord]:
        cur = self.conn.execute(
            "SELECT * FROM evidence_records WHERE tenant_id IN (?, 'SHARED')", (tenant_id,)
        )
        out: list[ContextRecord] = []
        for r in cur.fetchall():
            out.append(
                ContextRecord(
                    record_id=r["record_id"],
                    kind=r["kind"],
                    text=r["text"],
                    tokens=int(r["tokens"]),
                    epistemic=EpistemicStatus.AUTHORITATIVE_POLICY if r["kind"] == "policy" else EpistemicStatus.VERIFIED_FACT,
                    provenance=Provenance(r["record_id"], r["version"], source_origin=r["source_origin"]),
                    scope=EntitlementScope(
                        tenant_id=r["tenant_id"],
                        allowed_roles=tuple(r["allowed_roles"].split(",")),
                        jurisdiction=r["jurisdiction"],
                    ),
                    temporal=TemporalWindow(
                        valid_from=date.fromisoformat(r["valid_from"]) if r["valid_from"] else None,
                        valid_to=date.fromisoformat(r["valid_to"]) if r["valid_to"] else None,
                        recorded_from=datetime.fromisoformat(r["recorded_from"]),
                        recorded_to=datetime.fromisoformat(r["recorded_to"]) if r["recorded_to"] else None,
                    ),
                    mandatory=bool(r["mandatory"]),
                )
            )
        return out

    def save_manifest(self, build_id: str, tenant_id: str, target: str, sha: str, manifest: dict[str, Any]) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO build_manifests (build_id, tenant_id, target, manifest_sha256, manifest_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (build_id, tenant_id, target, sha, json.dumps(manifest, sort_keys=True), datetime.now(timezone.utc).isoformat()),
        )
        self.conn.commit()


class ContextPlatformAPI:
    """Service layer exposing authenticated `/v1/compile`, `/v1/evidence`, and `/v1/traces` operations."""

    def __init__(self, store: PersistentContextStore, api_tokens: dict[str, tuple[str, str]]) -> None:
        self.store = store
        self.api_tokens = api_tokens        # bearer_token -> (tenant_id, role)
        self.tracer = ContextTracer("lakeshore-context-platform")
        self.compiler = EnterpriseContextCompiler(ContextContract("platform-v1", max_tokens=8192))

    def authenticate(self, auth_header: str | None) -> tuple[str, str]:
        if not auth_header or not auth_header.startswith("Bearer "):
            raise PermissionError("Missing Bearer token")
        tok = auth_header.split(" ", 1)[1].strip()
        if tok not in self.api_tokens:
            raise PermissionError("Invalid Bearer token")
        return self.api_tokens[tok]

    def handle_compile(self, auth_header: str | None, body: dict[str, Any]) -> dict[str, Any]:
        tenant_id, role = self.authenticate(auth_header)
        t0 = datetime.now(timezone.utc)
        records = self.store.load_records_for_tenant(tenant_id)
        ir = ContextIR(
            program_id=body.get("program_id", "api-compile"),
            version="2.0",
            tenant_id=tenant_id,
            user_role=role,
            jurisdiction=body.get("jurisdiction", "ALL"),
            as_of_valid=date.fromisoformat(body.get("valid_at", date.today().isoformat())),
            as_of_known=datetime.fromisoformat(body["known_at"]) if "known_at" in body else datetime.now(),
            records=tuple(records),
            token_budget=int(body.get("token_budget", 4096)),
            output_reservation=int(body.get("output_reservation", 512)),
        )
        res = self.compiler.compile(ir, user_query=body["query"], target=body.get("target", "anthropic"))
        sha = res.manifest_sha256()
        self.store.save_manifest(res.build_id, tenant_id, res.rendered.target_family, sha, res.manifest)
        tid = self.tracer.new_trace_id(res.build_id)
        self.tracer.record_compiler_span(
            trace_id=tid,
            start=t0,
            end=datetime.now(timezone.utc),
            tenant_id=tenant_id,
            packet_hash=res.compiled_ir.content_hash(),
            input_tokens=res.compiled_ir.total_tokens(),
            admitted_ids=[r.record_id for r in res.compiled_ir.records],
            rejected_count=len(records) - len(res.compiled_ir.records),
            manifest=res.manifest,
        )
        return {
            "build_id": res.build_id,
            "trace_id": tid,
            "manifest_sha256": sha,
            "target": res.rendered.target_family,
            "admitted_records": [r.record_id for r in res.compiled_ir.records],
            "payload": res.rendered.payload,
        }


def create_http_server(api: ContextPlatformAPI, host: str = "127.0.0.1", port: int = 0) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(self, code: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/v1/health":
                self._send(200, {"status": "ok", "service": "lakeshore-context-platform"})
                return
            self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            try:
                if self.path == "/v1/compile":
                    self._send(200, api.handle_compile(self.headers.get("Authorization"), body))
                    return
                self._send(404, {"error": "not_found"})
            except PermissionError as exc:
                self._send(401, {"error": str(exc)})
            except Exception as exc:
                self._send(400, {"error": str(exc)})

    return HTTPServer((host, port), Handler)
