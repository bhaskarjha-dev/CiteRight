-- Migration 002: Documents and two-table temporal supersession graph.

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    version DATE NOT NULL,
    issuer TEXT NOT NULL CHECK (issuer IN ('RBI', 'SEBI', 'FCA', 'MAS', 'SEC', 'SYNTHETIC')),
    doc_type TEXT NOT NULL,
    title TEXT NOT NULL,
    official_ref TEXT NOT NULL,
    issued_on DATE NOT NULL,
    effective_from DATE NOT NULL,
    superseded_on DATE NULL,
    supersedes TEXT[] NOT NULL DEFAULT '{}',
    superseded_by TEXT NULL,
    amended_by TEXT[] NOT NULL DEFAULT '{}',
    applies_to TEXT[] NOT NULL,
    language TEXT NOT NULL DEFAULT 'en',
    source_url TEXT NOT NULL,
    fetched_at TIMESTAMPTZ NOT NULL,
    sha256 TEXT NOT NULL,
    terms_note TEXT NOT NULL,
    redistribution TEXT NOT NULL CHECK (redistribution IN ('allowed', 'permission-required', 'unknown')),
    link_only BOOLEAN NOT NULL DEFAULT FALSE,
    tenant_id TEXT NOT NULL CHECK (tenant_id IN ('public', 'tenant_a', 'tenant_b', 'tenant_c', 'tenant_d', 'tenant_e')),
    acl TEXT[] NOT NULL,
    classification TEXT NOT NULL CHECK (classification IN ('public', 'internal', 'restricted')),
    synthetic BOOLEAN NOT NULL DEFAULT FALSE,
    snapshot_tag TEXT NOT NULL
);

-- Supersession Table 1: Document-level lineage edges (amends, supersedes, repeals).
CREATE TABLE IF NOT EXISTS documents_lineage (
    edge_id BIGSERIAL PRIMARY KEY,
    source_doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    target_doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    relation_type TEXT NOT NULL CHECK (relation_type IN ('amends', 'supersedes', 'repeals')),
    effective_from DATE NOT NULL,
    affected_clauses TEXT[] NOT NULL DEFAULT '{}',
    evidence_note TEXT NOT NULL DEFAULT '',
    snapshot_tag TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    acl TEXT[] NOT NULL,
    UNIQUE (source_doc_id, target_doc_id, relation_type, effective_from, snapshot_tag)
);

-- Supersession Table 2: Point-in-time clause versions with non-overlapping in_force intervals.
CREATE TABLE IF NOT EXISTS clause_versions (
    clause_version_id TEXT PRIMARY KEY,
    clause_id TEXT NOT NULL,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    version DATE NOT NULL,
    effective_from DATE NOT NULL,
    superseded_on DATE NULL,
    in_force DATERANGE GENERATED ALWAYS AS (daterange(effective_from, superseded_on, '[)')) STORED,
    applies_to TEXT[] NOT NULL,
    heading_path TEXT[] NOT NULL DEFAULT '{}',
    page_start INTEGER NOT NULL CHECK (page_start >= 1),
    page_end INTEGER NOT NULL CHECK (page_end >= page_start),
    char_start INTEGER NOT NULL CHECK (char_start >= 0),
    char_end INTEGER NOT NULL CHECK (char_end >= char_start),
    text TEXT NOT NULL,
    text_sha256 TEXT NOT NULL,
    token_count INTEGER NOT NULL CHECK (token_count >= 0),
    official_refs TEXT[] NOT NULL DEFAULT '{}',
    link_only BOOLEAN NOT NULL DEFAULT FALSE,
    source_url TEXT NOT NULL,
    ts_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector(
            'simple',
            coalesce(clause_id, '') || ' ' || coalesce(citeright.immutable_array_join(heading_path, ' '), '') || ' ' || text
        )
    ) STORED,
    embedding HALFVEC(768) NULL,
    embedding_model TEXT NULL,
    first_seen_snapshot TEXT NOT NULL,
    last_seen_snapshot TEXT NOT NULL,
    tenant_id TEXT NOT NULL CHECK (tenant_id IN ('public', 'tenant_a', 'tenant_b', 'tenant_c', 'tenant_d', 'tenant_e')),
    acl TEXT[] NOT NULL,
    classification TEXT NOT NULL CHECK (classification IN ('public', 'internal', 'restricted')),
    synthetic BOOLEAN NOT NULL DEFAULT FALSE,
    CONSTRAINT no_overlapping_clause_force EXCLUDE USING gist (clause_id WITH =, in_force WITH &&)
);

CREATE INDEX IF NOT EXISTS idx_clause_versions_in_force ON clause_versions USING gist (in_force);
CREATE INDEX IF NOT EXISTS idx_clause_versions_ts_vector ON clause_versions USING gin (ts_vector);
CREATE INDEX IF NOT EXISTS idx_clause_versions_applies_to ON clause_versions USING gin (applies_to);
CREATE INDEX IF NOT EXISTS idx_clause_versions_official_refs ON clause_versions USING gin (official_refs);
CREATE INDEX IF NOT EXISTS idx_clause_versions_doc_id ON clause_versions (doc_id);
CREATE INDEX IF NOT EXISTS idx_clause_versions_embedding_hnsw
    ON clause_versions USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 128);
