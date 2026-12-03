-- 001_initial_context_schema.sql
-- Bitemporal Enterprise Context Platform Schema (PostgreSQL / SQLite compatible core DDL)

CREATE TABLE IF NOT EXISTS evidence_records (
    record_id       TEXT NOT NULL,
    version         TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    jurisdiction    TEXT NOT NULL,
    allowed_roles   TEXT NOT NULL,
    kind            TEXT NOT NULL,
    text            TEXT NOT NULL,
    tokens          INTEGER NOT NULL,
    mandatory       INTEGER NOT NULL DEFAULT 0,
    valid_from      TEXT,
    valid_to        TEXT,
    recorded_from   TEXT NOT NULL,
    recorded_to     TEXT,
    source_origin   TEXT NOT NULL DEFAULT 'document',
    PRIMARY KEY (record_id, version, recorded_from)
);

CREATE TABLE IF NOT EXISTS consent_ledger (
    event_id        TEXT PRIMARY KEY,
    subject_id      TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    purpose_tag     TEXT NOT NULL,
    granted         INTEGER NOT NULL,
    recorded_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_records (
    memory_id       TEXT PRIMARY KEY,
    subject_id      TEXT NOT NULL,
    tenant_id       TEXT NOT NULL,
    tier            TEXT NOT NULL,
    memory_key      TEXT NOT NULL,
    memory_value    TEXT NOT NULL,
    origin          TEXT NOT NULL,
    persistent      INTEGER NOT NULL,
    purpose_tags    TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    expires_at      TEXT
);

CREATE TABLE IF NOT EXISTS build_manifests (
    build_id        TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL,
    target          TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    manifest_json   TEXT NOT NULL,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS action_receipts (
    receipt_id              TEXT PRIMARY KEY,
    idempotency_key         TEXT UNIQUE NOT NULL,
    action_type             TEXT NOT NULL,
    status                  TEXT NOT NULL,
    compiled_packet_hash    TEXT NOT NULL,
    execution_state_version INTEGER NOT NULL,
    executed_at             TEXT NOT NULL,
    receipt_signature       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS context_outbox (
    event_id        TEXT PRIMARY KEY,
    tx_id           INTEGER NOT NULL,
    aggregate_key   TEXT NOT NULL,
    event_type      TEXT NOT NULL,
    payload_json    TEXT NOT NULL,
    published       INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL
);
