-- Migration 003: Synthetic tenant tables, exact-match cache, and FORCE ROW LEVEL SECURITY.

CREATE TABLE IF NOT EXISTS tenant_controls (
    control_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL CHECK (tenant_id IN ('tenant_a', 'tenant_b', 'tenant_c', 'tenant_d', 'tenant_e')),
    domain TEXT NOT NULL,
    owner_role TEXT NOT NULL,
    title TEXT NOT NULL,
    mapped_clauses TEXT[] NOT NULL DEFAULT '{}',
    acl TEXT[] NOT NULL,
    synthetic BOOLEAN NOT NULL DEFAULT TRUE,
    PRIMARY KEY (tenant_id, control_id)
);

CREATE TABLE IF NOT EXISTS tenant_roles (
    role_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL CHECK (tenant_id IN ('tenant_a', 'tenant_b', 'tenant_c', 'tenant_d', 'tenant_e')),
    role_name TEXT NOT NULL,
    approver_scope TEXT NOT NULL,
    acl TEXT[] NOT NULL,
    synthetic BOOLEAN NOT NULL DEFAULT TRUE,
    PRIMARY KEY (tenant_id, role_id)
);

CREATE TABLE IF NOT EXISTS tenant_impact_assessments (
    assessment_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL CHECK (tenant_id IN ('tenant_a', 'tenant_b', 'tenant_c', 'tenant_d', 'tenant_e')),
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    assessed_on DATE NOT NULL,
    status TEXT NOT NULL,
    summary TEXT NOT NULL,
    acl TEXT[] NOT NULL,
    synthetic BOOLEAN NOT NULL DEFAULT TRUE,
    PRIMARY KEY (tenant_id, assessment_id)
);

ALTER TABLE documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS documents_tenant_isolation ON documents;
CREATE POLICY documents_tenant_isolation ON documents
    USING (citeright.is_row_visible(tenant_id, acl))
    WITH CHECK (tenant_id = citeright.current_tenant_id());

ALTER TABLE documents_lineage ENABLE ROW LEVEL SECURITY;
ALTER TABLE documents_lineage FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS lineage_tenant_isolation ON documents_lineage;
CREATE POLICY lineage_tenant_isolation ON documents_lineage
    USING (citeright.is_row_visible(tenant_id, acl))
    WITH CHECK (tenant_id = citeright.current_tenant_id());

ALTER TABLE clause_versions ENABLE ROW LEVEL SECURITY;
ALTER TABLE clause_versions FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS clause_versions_tenant_isolation ON clause_versions;
CREATE POLICY clause_versions_tenant_isolation ON clause_versions
    USING (citeright.is_row_visible(tenant_id, acl))
    WITH CHECK (tenant_id = citeright.current_tenant_id());

ALTER TABLE tenant_controls ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_controls FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS controls_tenant_isolation ON tenant_controls;
CREATE POLICY controls_tenant_isolation ON tenant_controls
    USING (citeright.is_row_visible(tenant_id, acl))
    WITH CHECK (tenant_id = citeright.current_tenant_id());

ALTER TABLE tenant_roles ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_roles FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS roles_tenant_isolation ON tenant_roles;
CREATE POLICY roles_tenant_isolation ON tenant_roles
    USING (citeright.is_row_visible(tenant_id, acl))
    WITH CHECK (tenant_id = citeright.current_tenant_id());

ALTER TABLE tenant_impact_assessments ENABLE ROW LEVEL SECURITY;
ALTER TABLE tenant_impact_assessments FORCE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS assessments_tenant_isolation ON tenant_impact_assessments;
CREATE POLICY assessments_tenant_isolation ON tenant_impact_assessments
    USING (citeright.is_row_visible(tenant_id, acl))
    WITH CHECK (tenant_id = citeright.current_tenant_id());

GRANT SELECT ON documents, documents_lineage, clause_versions, tenant_controls, tenant_roles, tenant_impact_assessments TO citeright_app;
