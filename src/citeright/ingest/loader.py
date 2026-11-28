"""Idempotent PostgreSQL snapshot loader for C1 manifests, clauses, and tenant records."""

from __future__ import annotations

import asyncio
import hashlib
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import psycopg
from jsonschema import validate

from citeright.config import REPO_ROOT, Settings
from citeright.db.retrieval import format_contextual_clause_text

MANIFEST_SCHEMA_PATH = REPO_ROOT / "contracts/c1/manifest.schema.json"


def load_embedding_cache(cache_path: Path) -> dict[str, list[float]]:
    """Load cached SHA-256 -> vector mappings from a JSONL cache file if present."""
    cached: dict[str, list[float]] = {}
    if not cache_path.exists():
        return cached
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            cached[str(obj["sha"])] = [float(x) for x in obj["vec"]]
    return cached


def append_embedding_cache(cache_path: Path, entries: list[tuple[str, list[float]]]) -> None:
    """Append newly computed embeddings to the persistent JSONL embedding cache."""
    if not entries:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as cf:
        for sha, vec in entries:
            cf.write(json.dumps({"sha": sha, "vec": [round(float(x), 6) for x in vec]}) + "\n")


def hydrate_vectors_from_cache(
    texts: list[str],
    cache_path: Path,
    *,
    embed_missing: bool = False,
) -> list[list[float] | None]:
    """Resolve 768-dim vectors from JSONL cache by SHA-256, optionally encoding missing items via local ONNX."""
    cached = load_embedding_cache(cache_path)
    hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
    resolved: list[list[float] | None] = [cached.get(h) for h in hashes]
    if embed_missing and any(v is None for v in resolved):
        from citeright.llm import get_local_onnx_embedder

        emb = get_local_onnx_embedder()
        if emb is not None:
            unique_missing: dict[str, str] = {}
            for idx, v in enumerate(resolved):
                if v is None:
                    unique_missing.setdefault(hashes[idx], texts[idx])
            new_hashes = list(unique_missing.keys())
            vecs = emb.embed_batch([unique_missing[h] for h in new_hashes], is_query=False)
            new_entries = list(zip(new_hashes, vecs, strict=True))
            append_embedding_cache(cache_path, new_entries)
            for sha, vec in new_entries:
                cached[sha] = vec
            for idx, h in enumerate(hashes):
                if resolved[idx] is None:
                    resolved[idx] = cached.get(h)
    return resolved


def validate_manifest_dict(manifest: dict[str, Any]) -> None:
    """Validate a C1 manifest dictionary against contracts/c1/manifest.schema.json."""
    schema = json.loads(MANIFEST_SCHEMA_PATH.read_text(encoding="utf-8"))
    validate(instance=manifest, schema=schema)


async def load_snapshot_to_postgres(
    manifest_path: Path,
    database_admin_url: str,
    *,
    embed_missing: bool = False,
    cache_dir: Path | None = None,
) -> dict[str, int]:
    """Load validated C1 manifest, clauses, embeddings, lineage, and tenant records idempotently into PG."""
    manifest = await asyncio.to_thread(lambda: json.loads(manifest_path.read_text(encoding="utf-8")))
    validate_manifest_dict(manifest)

    snap_dir = manifest_path.parent
    snapshot_tag = str(manifest["snapshot_tag"])
    clauses_path = snap_dir / "clauses.jsonl"
    clauses = await asyncio.to_thread(
        lambda: [
            json.loads(line) for line in clauses_path.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    )

    docs_by_id = {str(doc["doc_id"]): doc for doc in manifest["documents"]}
    resolved_cache_dir = cache_dir or (REPO_ROOT / "data/cache/embeddings")
    ctx_texts: list[str] = []
    raw_texts: list[str] = []
    for c in clauses:
        doc = docs_by_id.get(str(c["doc_id"]), {})
        raw_text = str(c["text"])
        raw_texts.append(raw_text)
        ctx_texts.append(
            format_contextual_clause_text(
                doc_title=str(c.get("doc_title") or doc.get("title", "")),
                official_ref=str(c.get("official_ref") or doc.get("official_ref", "")),
                issuer=str(c.get("issuer") or doc.get("issuer", "")),
                effective_from=str(c["effective_from"]),
                applies_to=c.get("applies_to") or doc.get("applies_to", []),
                heading_path=c.get("heading_path", []),
                text=raw_text,
            )
        )

    ctx_vecs = await asyncio.to_thread(
        hydrate_vectors_from_cache,
        ctx_texts,
        resolved_cache_dir / "multilingual_e5_base_ctx.jsonl",
        embed_missing=embed_missing,
    )
    raw_vecs = await asyncio.to_thread(
        hydrate_vectors_from_cache,
        raw_texts,
        resolved_cache_dir / "multilingual_e5_base_raw.jsonl",
        embed_missing=False,
    )

    embedded_count = 0
    async with await psycopg.AsyncConnection.connect(database_admin_url) as conn, conn.transaction():
        for doc in manifest["documents"]:
            await conn.execute(
                """
                    INSERT INTO documents (
                        doc_id, version, issuer, doc_type, title, official_ref, issued_on,
                        effective_from, superseded_on, supersedes, superseded_by, amended_by,
                        applies_to, language, source_url, fetched_at, sha256, terms_note,
                        redistribution, link_only, tenant_id, acl, classification, synthetic,
                        snapshot_tag
                    ) VALUES (
                        %(doc_id)s, %(version)s, %(issuer)s, %(doc_type)s, %(title)s,
                        %(official_ref)s, %(issued_on)s, %(effective_from)s, %(superseded_on)s,
                        %(supersedes)s, %(superseded_by)s, %(amended_by)s, %(applies_to)s,
                        %(language)s, %(source_url)s, %(fetched_at)s, %(sha256)s, %(terms_note)s,
                        %(redistribution)s, %(link_only)s, %(tenant_id)s, %(acl)s,
                        %(classification)s, %(synthetic)s, %(snapshot_tag)s
                    )
                    ON CONFLICT (doc_id) DO UPDATE SET
                        version = EXCLUDED.version,
                        title = EXCLUDED.title,
                        official_ref = EXCLUDED.official_ref,
                        effective_from = EXCLUDED.effective_from,
                        superseded_on = EXCLUDED.superseded_on,
                        supersedes = EXCLUDED.supersedes,
                        superseded_by = EXCLUDED.superseded_by,
                        amended_by = EXCLUDED.amended_by,
                        applies_to = EXCLUDED.applies_to,
                        source_url = EXCLUDED.source_url,
                        fetched_at = EXCLUDED.fetched_at,
                        sha256 = EXCLUDED.sha256,
                        terms_note = EXCLUDED.terms_note,
                        redistribution = EXCLUDED.redistribution,
                        link_only = EXCLUDED.link_only,
                        acl = EXCLUDED.acl,
                        classification = EXCLUDED.classification,
                        snapshot_tag = EXCLUDED.snapshot_tag
                    """,
                {
                    **doc,
                    "version": date.fromisoformat(doc["version"]),
                    "issued_on": date.fromisoformat(doc["issued_on"]),
                    "effective_from": date.fromisoformat(doc["effective_from"]),
                    "superseded_on": (
                        date.fromisoformat(doc["superseded_on"]) if doc.get("superseded_on") else None
                    ),
                    "fetched_at": datetime.fromisoformat(doc["fetched_at"]),
                    "language": doc.get("language", "en"),
                    "link_only": bool(doc.get("link_only", False)),
                    "snapshot_tag": snapshot_tag,
                },
            )

        for edge in manifest["lineage"]:
            await conn.execute(
                """
                    INSERT INTO documents_lineage (
                        source_doc_id, target_doc_id, relation_type, effective_from,
                        affected_clauses, evidence_note, snapshot_tag, tenant_id, acl
                    ) VALUES (
                        %(source_doc_id)s, %(target_doc_id)s, %(relation_type)s,
                        %(effective_from)s, %(affected_clauses)s, %(evidence_note)s,
                        %(snapshot_tag)s, 'public', ARRAY['public']
                    )
                    ON CONFLICT (source_doc_id, target_doc_id, relation_type, effective_from, snapshot_tag)
                    DO NOTHING
                    """,
                {
                    **edge,
                    "effective_from": date.fromisoformat(edge["effective_from"]),
                    "affected_clauses": edge.get("affected_clauses", []),
                    "evidence_note": edge.get("evidence_note", ""),
                    "snapshot_tag": snapshot_tag,
                },
            )

        for idx, c in enumerate(clauses):
            cv_id = f"{c['clause_id']}@{c['effective_from']}"
            vec = c.get("embedding")
            vec_model = c.get("embedding_model")
            if not vec and ctx_vecs[idx] is not None:
                vec = ctx_vecs[idx]
                vec_model = vec_model or "intfloat/multilingual-e5-base#ctx"
            elif not vec and raw_vecs[idx] is not None:
                vec = raw_vecs[idx]
                vec_model = vec_model or "intfloat/multilingual-e5-base"
            if vec:
                embedded_count += 1
            vec_lit = "[" + ",".join(f"{float(x):.6f}" for x in vec) + "]" if vec else None
            await conn.execute(
                """
                    INSERT INTO clause_versions (
                        clause_version_id, clause_id, doc_id, version, effective_from,
                        superseded_on, applies_to, heading_path, page_start, page_end,
                        char_start, char_end, text, text_sha256, token_count, official_refs,
                        link_only, source_url, embedding, embedding_model, first_seen_snapshot,
                        last_seen_snapshot, tenant_id, acl, classification, synthetic
                    ) VALUES (
                        %(clause_version_id)s, %(clause_id)s, %(doc_id)s, %(version)s,
                        %(effective_from)s, %(superseded_on)s, %(applies_to)s,
                        %(heading_path)s, %(page_start)s, %(page_end)s, %(char_start)s,
                        %(char_end)s, %(text)s, %(text_sha256)s, %(token_count)s,
                        %(official_refs)s, %(link_only)s, %(source_url)s,
                        %(embedding)s::halfvec(768), %(embedding_model)s,
                        %(first_seen_snapshot)s, %(last_seen_snapshot)s,
                        %(tenant_id)s, %(acl)s, %(classification)s, %(synthetic)s
                    )
                    ON CONFLICT (clause_version_id) DO UPDATE SET
                        superseded_on = EXCLUDED.superseded_on,
                        applies_to = EXCLUDED.applies_to,
                        heading_path = EXCLUDED.heading_path,
                        text = EXCLUDED.text,
                        text_sha256 = EXCLUDED.text_sha256,
                        token_count = EXCLUDED.token_count,
                        official_refs = EXCLUDED.official_refs,
                        link_only = EXCLUDED.link_only,
                        source_url = EXCLUDED.source_url,
                        last_seen_snapshot = EXCLUDED.last_seen_snapshot,
                        acl = EXCLUDED.acl,
                        classification = EXCLUDED.classification,
                        embedding = COALESCE(EXCLUDED.embedding, clause_versions.embedding),
                        embedding_model = COALESCE(EXCLUDED.embedding_model, clause_versions.embedding_model)
                    """,
                {
                    "clause_version_id": cv_id,
                    "clause_id": c["clause_id"],
                    "doc_id": c["doc_id"],
                    "version": date.fromisoformat(c["version"]),
                    "effective_from": date.fromisoformat(c["effective_from"]),
                    "superseded_on": (date.fromisoformat(c["superseded_on"]) if c.get("superseded_on") else None),
                    "applies_to": c["applies_to"],
                    "heading_path": c["heading_path"],
                    "page_start": int(c["page_start"]),
                    "page_end": int(c["page_end"]),
                    "char_start": int(c["char_start"]),
                    "char_end": int(c["char_end"]),
                    "text": c["text"],
                    "text_sha256": c["text_sha256"],
                    "token_count": len(c["text"].split()),
                    "official_refs": c.get("official_refs", []),
                    "link_only": bool(c.get("link_only", False)),
                    "source_url": c["source_url"],
                    "embedding": vec_lit,
                    "embedding_model": vec_model,
                    "first_seen_snapshot": c["first_seen_snapshot"],
                    "last_seen_snapshot": c["last_seen_snapshot"],
                    "tenant_id": c["tenant_id"],
                    "acl": c["acl"],
                    "classification": c["classification"],
                    "synthetic": bool(c.get("synthetic", False)),
                },
            )

        tenants_root = snap_dir / "tenants"
        if tenants_root.exists():
            for tdir in sorted(tenants_root.iterdir()):
                if not tdir.is_dir():
                    continue
                tid = tdir.name
                for ctrl in json.loads((tdir / "controls.json").read_text(encoding="utf-8")):
                    await conn.execute(
                        """
                            INSERT INTO tenant_controls (
                                control_id, tenant_id, domain, owner_role, title,
                                mapped_clauses, acl, synthetic
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, true)
                            ON CONFLICT (tenant_id, control_id) DO UPDATE SET
                                title = EXCLUDED.title,
                                mapped_clauses = EXCLUDED.mapped_clauses
                            """,
                        (
                            ctrl["control_id"],
                            tid,
                            ctrl["domain"],
                            ctrl["owner_role"],
                            ctrl["title"],
                            ctrl["mapped_clauses"],
                            ctrl["acl"],
                        ),
                    )
                for role in json.loads((tdir / "roles.json").read_text(encoding="utf-8")):
                    await conn.execute(
                        """
                            INSERT INTO tenant_roles (
                                role_id, tenant_id, role_name, approver_scope, acl, synthetic
                            ) VALUES (%s, %s, %s, %s, %s, true)
                            ON CONFLICT (tenant_id, role_id) DO UPDATE SET
                                approver_scope = EXCLUDED.approver_scope
                            """,
                        (
                            role["role_id"],
                            tid,
                            role["role_name"],
                            role["approver_scope"],
                            role["acl"],
                        ),
                    )
                for ia in json.loads((tdir / "impact_assessments.json").read_text(encoding="utf-8")):
                    await conn.execute(
                        """
                            INSERT INTO tenant_impact_assessments (
                                assessment_id, tenant_id, doc_id, assessed_on, status,
                                summary, acl, synthetic
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, true)
                            ON CONFLICT (tenant_id, assessment_id) DO UPDATE SET
                                status = EXCLUDED.status,
                                summary = EXCLUDED.summary
                            """,
                        (
                            ia["assessment_id"],
                            tid,
                            ia["doc_id"],
                            date.fromisoformat(ia["assessed_on"]),
                            ia["status"],
                            ia["summary"],
                            ia["acl"],
                        ),
                    )

    return {
        "documents": len(manifest["documents"]),
        "lineage": len(manifest["lineage"]),
        "clauses": len(clauses),
        "embedded": embedded_count,
        "tenants": len(manifest["tenants"]),
    }


def seed_manifest_sync(manifest_path: str, *, embed_missing: bool = False) -> dict[str, int]:
    """Synchronously load a C1 snapshot into PostgreSQL."""
    return asyncio.run(
        load_snapshot_to_postgres(
            Path(manifest_path),
            Settings().database_admin_url,
            embed_missing=embed_missing,
        )
    )
