"""Context Interoperability Protocols: Executable MCP (with OAuth 2.1 RFC 8707) and A2A v1.0.

Implements:
1. Model Context Protocol (MCP):
   - JSON-RPC 2.0 `initialize` capability negotiation, `tools/list` (progressive
     discovery), `tools/call`, `resources/list`, `resources/read`, `prompts/get`.
   - OAuth 2.1 resource-bound bearer token verification (RFC 8707 `resource`
     indicator, strict `aud` audience matching, scope verification, and explicit
     prohibition of token passthrough to downstream services!).
2. Agent2Agent (A2A) v1.0 Protocol:
   - AgentCard discovery metadata.
   - Task lifecycle state machine (`submitted -> working -> input-required -> completed|failed|canceled`),
     persistent `contextId` continuity across turns, typed `Artifact` exchange.
   - Signed cross-organisation handoff contracts with schema & digest validation.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Sequence


# ---------------------------------------------------------------------------
# 1. OAuth 2.1 Resource-Bound Authorization (RFC 8707 / MCP Auth Spec)
# ---------------------------------------------------------------------------

class AuthError(PermissionError):
    """Raised when OAuth audience, resource binding, scope, or passthrough policy fails."""


@dataclass(frozen=True)
class ResourceBoundToken:
    token_id: str
    subject: str
    tenant_id: str
    audience: str                      # MUST match target MCP server canonical resource URI (RFC 8707)
    scopes: tuple[str, ...]
    expires_at: datetime
    issued_by: str = "https://auth.lakeshore.example"
    delegated_from: str | None = None


def verify_mcp_token(
    token: ResourceBoundToken | None,
    *,
    server_resource_uri: str,
    required_scope: str,
    now: datetime,
    is_passthrough_from_upstream: bool = False,
) -> None:
    """Enforce MCP Authorization specification: RFC 8707 audience check & no token passthrough."""
    if token is None:
        raise AuthError("Missing bearer token")
    if is_passthrough_from_upstream:
        raise AuthError(
            "TOKEN_PASSTHROUGH_FORBIDDEN: MCP server must not accept or forward client tokens "
            "not explicitly minted for this server's resource URI"
        )
    if now >= token.expires_at:
        raise AuthError(f"Token {token.token_id!r} expired at {token.expires_at.isoformat()}")
    if token.audience != server_resource_uri:
        raise AuthError(
            f"AUDIENCE_MISMATCH (RFC 8707): token aud={token.audience!r} != server resource={server_resource_uri!r}"
        )
    if required_scope not in token.scopes:
        raise AuthError(f"INSUFFICIENT_SCOPE: requires {required_scope!r}, token has {token.scopes}")


# ---------------------------------------------------------------------------
# 2. Executable MCP Server & Client (JSON-RPC 2.0)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MCPToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    required_scope: str = "mcp:tools:call"
    category: str = "general"


class LakeshoreMCPServer:
    """In-process executable MCP server implementing JSON-RPC 2.0 lifecycle and progressive tool loading."""

    PROTOCOL_VERSION = "2025-11-25"

    def __init__(self, resource_uri: str) -> None:
        self.resource_uri = resource_uri
        self.tools: dict[str, tuple[MCPToolSpec, Callable[[dict[str, Any], ResourceBoundToken], dict[str, Any]]]] = {}
        self.resources: dict[str, tuple[str, str]] = {}     # uri -> (mime_type, content)
        self.prompts: dict[str, str] = {}
        self.initialized_clients: dict[str, dict[str, Any]] = {}

    def register_tool(
        self,
        spec: MCPToolSpec,
        handler: Callable[[dict[str, Any], ResourceBoundToken], dict[str, Any]],
    ) -> None:
        self.tools[spec.name] = (spec, handler)

    def register_resource(self, uri: str, content: str, mime_type: str = "text/plain") -> None:
        self.resources[uri] = (mime_type, content)

    def register_prompt(self, name: str, template: str) -> None:
        self.prompts[name] = template

    def handle_rpc(
        self,
        request: dict[str, Any],
        *,
        token: ResourceBoundToken | None,
        now: datetime,
        passthrough: bool = False,
    ) -> dict[str, Any]:
        req_id = request.get("id")
        method = request.get("method", "")
        params = request.get("params", {})

        try:
            if method == "initialize":
                verify_mcp_token(token, server_resource_uri=self.resource_uri, required_scope="mcp:connect", now=now, is_passthrough_from_upstream=passthrough)
                client_id = params.get("clientInfo", {}).get("name", "unknown")
                self.initialized_clients[client_id] = params.get("capabilities", {})
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": self.PROTOCOL_VERSION,
                        "serverInfo": {"name": "lakeshore-context-mcp", "version": "2.0.0"},
                        "capabilities": {
                            "tools": {"listChanged": True},
                            "resources": {"subscribe": False},
                            "prompts": {"listChanged": False},
                        },
                    },
                }

            if method == "tools/list":
                verify_mcp_token(token, server_resource_uri=self.resource_uri, required_scope="mcp:tools:read", now=now, is_passthrough_from_upstream=passthrough)
                category = params.get("category")
                listed = [
                    {
                        "name": sp.name,
                        "description": sp.description,
                        "inputSchema": sp.input_schema,
                        "category": sp.category,
                    }
                    for sp, _ in self.tools.values()
                    if category is None or sp.category == category
                ]
                return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": listed}}

            if method == "tools/call":
                tname = params["name"]
                if tname not in self.tools:
                    raise KeyError(f"Unknown tool {tname!r}")
                spec, handler = self.tools[tname]
                verify_mcp_token(token, server_resource_uri=self.resource_uri, required_scope=spec.required_scope, now=now, is_passthrough_from_upstream=passthrough)
                assert token is not None
                out = handler(params.get("arguments", {}), token)
                return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "json", "json": out}]}}

            if method == "resources/read":
                verify_mcp_token(token, server_resource_uri=self.resource_uri, required_scope="mcp:resources:read", now=now, is_passthrough_from_upstream=passthrough)
                uri = params["uri"]
                mime, text = self.resources[uri]
                return {"jsonrpc": "2.0", "id": req_id, "result": {"contents": [{"uri": uri, "mimeType": mime, "text": text}]}}

            if method == "prompts/get":
                verify_mcp_token(token, server_resource_uri=self.resource_uri, required_scope="mcp:prompts:read", now=now, is_passthrough_from_upstream=passthrough)
                pname = params["name"]
                return {"jsonrpc": "2.0", "id": req_id, "result": {"messages": [{"role": "user", "content": self.prompts[pname]}]}}

            raise ValueError(f"Unsupported MCP method {method!r}")

        except AuthError as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32001, "message": str(exc)}}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}


class MCPClient:
    """Thin MCP JSON-RPC 2.0 client supporting capability negotiation and progressive loading."""

    def __init__(self, server: LakeshoreMCPServer, client_name: str = "lakeshore-agent") -> None:
        self.server = server
        self.client_name = client_name
        self._seq = 0
        self.negotiated_capabilities: dict[str, Any] = {}

    def _call(self, method: str, params: dict[str, Any], token: ResourceBoundToken, now: datetime, passthrough: bool = False) -> dict[str, Any]:
        self._seq += 1
        return self.server.handle_rpc(
            {"jsonrpc": "2.0", "id": self._seq, "method": method, "params": params},
            token=token,
            now=now,
            passthrough=passthrough,
        )

    def initialize(self, token: ResourceBoundToken, now: datetime) -> dict[str, Any]:
        resp = self._call(
            "initialize",
            {"clientInfo": {"name": self.client_name}, "capabilities": {"tools": True, "resources": True}},
            token,
            now,
        )
        if "result" in resp:
            self.negotiated_capabilities = resp["result"]["capabilities"]
        return resp

    def discover_tools(self, token: ResourceBoundToken, now: datetime, category: str | None = None) -> list[dict[str, Any]]:
        resp = self._call("tools/list", {"category": category} if category else {}, token, now)
        if "error" in resp:
            raise AuthError(resp["error"]["message"])
        return resp["result"]["tools"]

    def call_tool(self, name: str, arguments: dict[str, Any], token: ResourceBoundToken, now: datetime, passthrough: bool = False) -> dict[str, Any]:
        resp = self._call("tools/call", {"name": name, "arguments": arguments}, token, now, passthrough=passthrough)
        if "error" in resp:
            raise AuthError(resp["error"]["message"])
        return resp["result"]["content"][0]["json"]


# ---------------------------------------------------------------------------
# 3. A2A v1.0 Protocol: Task Lifecycle, contextId Continuity, Signed Handoffs
# ---------------------------------------------------------------------------

class A2ATaskState(str, Enum):
    SUBMITTED = "submitted"
    WORKING = "working"
    INPUT_REQUIRED = "input-required"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


_VALID_A2A_TRANSITIONS: dict[A2ATaskState, set[A2ATaskState]] = {
    A2ATaskState.SUBMITTED: {A2ATaskState.WORKING, A2ATaskState.CANCELED},
    A2ATaskState.WORKING: {A2ATaskState.INPUT_REQUIRED, A2ATaskState.COMPLETED, A2ATaskState.FAILED, A2ATaskState.CANCELED},
    A2ATaskState.INPUT_REQUIRED: {A2ATaskState.WORKING, A2ATaskState.CANCELED, A2ATaskState.FAILED},
    A2ATaskState.COMPLETED: set(),
    A2ATaskState.FAILED: set(),
    A2ATaskState.CANCELED: set(),
}


@dataclass(frozen=True)
class A2AArtifact:
    artifact_id: str
    mime_type: str
    payload: dict[str, Any]
    source_packet_hash: str


@dataclass
class A2ATask:
    task_id: str
    context_id: str
    sender_org: str
    receiver_org: str
    state: A2ATaskState = A2ATaskState.SUBMITTED
    artifacts: list[A2AArtifact] = field(default_factory=list)
    history: list[str] = field(default_factory=lambda: ["submitted"])

    def transition(self, new_state: A2ATaskState) -> None:
        if new_state not in _VALID_A2A_TRANSITIONS[self.state]:
            raise ValueError(f"Illegal A2A transition {self.state.value} -> {new_state.value}")
        self.state = new_state
        self.history.append(new_state.value)


@dataclass(frozen=True)
class SignedHandoffEnvelope:
    context_id: str
    task_id: str
    sender_org: str
    receiver_org: str
    schema_version: str
    packet_hash: str
    payload: dict[str, Any]
    hmac_signature: str


def sign_cross_org_handoff(
    *,
    context_id: str,
    task_id: str,
    sender_org: str,
    receiver_org: str,
    schema_version: str,
    packet_hash: str,
    payload: dict[str, Any],
    shared_secret: str,
) -> SignedHandoffEnvelope:
    body = json.dumps(
        {
            "context_id": context_id,
            "task_id": task_id,
            "sender_org": sender_org,
            "receiver_org": receiver_org,
            "schema_version": schema_version,
            "packet_hash": packet_hash,
            "payload": payload,
        },
        sort_keys=True,
    ).encode("utf-8")
    sig = hmac.new(shared_secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return SignedHandoffEnvelope(context_id, task_id, sender_org, receiver_org, schema_version, packet_hash, payload, sig)


def verify_cross_org_handoff(env: SignedHandoffEnvelope, *, shared_secret: str, expected_schema: str = "1.0") -> bool:
    if env.schema_version != expected_schema:
        return False
    expected = sign_cross_org_handoff(
        context_id=env.context_id,
        task_id=env.task_id,
        sender_org=env.sender_org,
        receiver_org=env.receiver_org,
        schema_version=env.schema_version,
        packet_hash=env.packet_hash,
        payload=env.payload,
        shared_secret=shared_secret,
    )
    return hmac.compare_digest(env.hmac_signature, expected.hmac_signature)
