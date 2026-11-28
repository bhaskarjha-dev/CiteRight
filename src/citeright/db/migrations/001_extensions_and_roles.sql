-- Migration 001: Extensions, non-bypass RLS application role, and session helpers.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS btree_gist;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'citeright_app') THEN
        CREATE ROLE citeright_app LOGIN PASSWORD 'citeright_app' NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS;
    END IF;
END $$;

CREATE SCHEMA IF NOT EXISTS citeright;
GRANT USAGE ON SCHEMA public TO citeright_app;
GRANT USAGE ON SCHEMA citeright TO citeright_app;

CREATE OR REPLACE FUNCTION citeright.current_tenant_id() RETURNS TEXT
LANGUAGE sql STABLE AS $$
    SELECT NULLIF(current_setting('app.tenant_id', true), '');
$$;

CREATE OR REPLACE FUNCTION citeright.current_acl_groups() RETURNS TEXT[]
LANGUAGE sql STABLE AS $$
    SELECT CASE
        WHEN NULLIF(current_setting('app.acl_groups', true), '') IS NULL THEN ARRAY[]::TEXT[]
        ELSE string_to_array(current_setting('app.acl_groups', true), ',')
    END;
$$;

CREATE OR REPLACE FUNCTION citeright.immutable_array_join(arr TEXT[], sep TEXT) RETURNS TEXT
LANGUAGE sql IMMUTABLE STRICT PARALLEL SAFE AS $$
    SELECT array_to_string(arr, sep);
$$;

CREATE OR REPLACE FUNCTION citeright.is_row_visible(row_tenant TEXT, row_acl TEXT[]) RETURNS BOOLEAN
LANGUAGE sql STABLE AS $$
    SELECT (
        citeright.current_tenant_id() IS NOT NULL
        AND (
            (row_tenant = 'public' AND 'public' = ANY(row_acl))
            OR (
                row_tenant = citeright.current_tenant_id()
                AND row_acl && citeright.current_acl_groups()
            )
        )
    );
$$;

GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA citeright TO citeright_app;
