-- Core Reciprocal Rank Fusion (k = 60) + PostgreSQL FORCE RLS retrieval query.
-- Executed inside a READ ONLY transaction after:
--   SELECT set_config('app.tenant_id', $tenant_id, true);
--   SELECT set_config('app.acl_groups', $acl_groups_csv, true);
--   SET LOCAL hnsw.iterative_scan = 'relaxed_order';

WITH eligible AS (
    SELECT
        cv.clause_version_id,
        cv.clause_id,
        cv.doc_id,
        cv.version,
        cv.effective_from,
        cv.superseded_on,
        cv.applies_to,
        cv.heading_path,
        cv.page_start,
        cv.page_end,
        cv.char_start,
        cv.char_end,
        cv.text,
        cv.text_sha256,
        cv.official_refs,
        cv.link_only,
        cv.source_url,
        cv.ts_vector,
        cv.embedding,
        cv.tenant_id,
        cv.classification,
        d.issuer,
        d.title AS doc_title,
        d.official_ref
    FROM clause_versions cv
    JOIN documents d ON d.doc_id = cv.doc_id
    WHERE (%(include_superseded)s::boolean OR cv.in_force @> %(as_of)s::date)
      AND (%(applies_to)s::text IS NULL OR %(applies_to)s::text = ANY(cv.applies_to))
      AND (%(exclude_doc_ids)s::text[] IS NULL OR NOT (cv.doc_id = ANY(%(exclude_doc_ids)s::text[])))
      AND (%(exclude_clause_ids)s::text[] IS NULL OR NOT (cv.clause_id = ANY(%(exclude_clause_ids)s::text[])))
),
lexical AS (
    SELECT
        clause_version_id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(ts_vector, websearch_to_tsquery('simple', %(query_text)s), 32) DESC,
                     effective_from DESC,
                     clause_id ASC
        ) AS lex_rank,
        ts_rank_cd(ts_vector, websearch_to_tsquery('simple', %(query_text)s), 32) AS lex_score
    FROM eligible
    WHERE %(query_text)s <> ''
      AND ts_vector @@ websearch_to_tsquery('simple', %(query_text)s)
    ORDER BY lex_score DESC
    LIMIT %(leg_k)s
),
dense AS (
    SELECT
        clause_version_id,
        ROW_NUMBER() OVER (
            ORDER BY (embedding <=> %(query_vector)s::halfvec(768)) ASC,
                     effective_from DESC,
                     clause_id ASC
        ) AS dense_rank,
        1.0 - (embedding <=> %(query_vector)s::halfvec(768)) AS dense_score
    FROM eligible
    WHERE %(query_vector)s::halfvec(768) IS NOT NULL
      AND embedding IS NOT NULL
    ORDER BY (embedding <=> %(query_vector)s::halfvec(768)) ASC
    LIMIT %(leg_k)s
),
idref AS (
    SELECT
        clause_version_id,
        ROW_NUMBER() OVER (ORDER BY effective_from DESC, clause_id ASC) AS id_rank
    FROM eligible
    WHERE cardinality(%(extracted_refs)s::text[]) > 0
      AND (
          clause_id = ANY(%(extracted_refs)s::text[])
          OR split_part(clause_id, '#', 2) = ANY(%(extracted_refs)s::text[])
          OR doc_id = ANY(%(extracted_refs)s::text[])
          OR official_ref = ANY(%(extracted_refs)s::text[])
          OR official_refs && %(extracted_refs)s::text[]
      )
    LIMIT %(leg_k)s
),
fused AS (
    SELECT
        COALESCE(l.clause_version_id, v.clause_version_id, r.clause_version_id) AS clause_version_id,
        (
            COALESCE(1.0 / (60.0 + l.lex_rank), 0.0)
            + COALESCE(1.0 / (60.0 + v.dense_rank), 0.0)
            + COALESCE(1.5 / (60.0 + r.id_rank), 0.0)
        ) AS rrf_score,
        l.lex_rank,
        v.dense_rank,
        r.id_rank
    FROM lexical l
    FULL OUTER JOIN dense v USING (clause_version_id)
    FULL OUTER JOIN idref r USING (clause_version_id)
)
SELECT
    e.clause_version_id,
    e.clause_id,
    e.doc_id,
    e.doc_title,
    e.issuer,
    e.official_ref,
    e.version,
    e.effective_from,
    e.superseded_on,
    e.applies_to,
    e.heading_path,
    e.page_start,
    e.page_end,
    e.char_start,
    e.char_end,
    e.text,
    e.text_sha256,
    e.link_only,
    e.source_url,
    e.tenant_id,
    e.classification,
    f.rrf_score,
    f.lex_rank,
    f.dense_rank,
    f.id_rank
FROM fused f
JOIN eligible e USING (clause_version_id)
ORDER BY f.rrf_score DESC, e.effective_from DESC, e.clause_id ASC
LIMIT %(candidate_limit)s;
