"""Two-table supersession graph builder (amends, supersedes, repeals, effective_from)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

_SUPERSEDE_RE = re.compile(
    r"(?:in\s+supersession\s+of|supersedes?)\s+(?:circular|master\s+direction)?\s*"
    r"([A-Z]{2,5}/[0-9]{4}-[0-9]{2}/[0-9]+|[A-Z0-9./-]{6,})",
    re.IGNORECASE,
)
_AMEND_RE = re.compile(
    r"(?:amends?|partially\s+modif(?:y|ies))\s+(?:circular|master\s+direction)?\s*"
    r"([A-Z]{2,5}/[0-9]{4}-[0-9]{2}/[0-9]+|[A-Z0-9./-]{6,})",
    re.IGNORECASE,
)
_REPEAL_RE = re.compile(
    r"(?:repeals?|withdraws?)\s+(?:circular|master\s+direction)?\s*"
    r"([A-Z]{2,5}/[0-9]{4}-[0-9]{2}/[0-9]+|[A-Z0-9./-]{6,})",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class LineageEdge:
    """Directed temporal relation between two regulatory documents."""

    source_doc_id: str
    target_doc_id: str
    relation_type: str
    effective_from: date
    affected_clauses: tuple[str, ...] = ()
    evidence_note: str = ""
    snapshot_tag: str = "corpus-fixture-v2"
    tenant_id: str = "public"
    acl: tuple[str, ...] = ("public",)


def extract_lineage_hints(text: str) -> list[tuple[str, str]]:
    """Extract (relation_type, target_official_ref) hints from regulatory text."""
    hints: list[tuple[str, str]] = []
    for rel, pattern in (
        ("supersedes", _SUPERSEDE_RE),
        ("amends", _AMEND_RE),
        ("repeals", _REPEAL_RE),
    ):
        for match in pattern.findall(text):
            cleaned = match.strip(".,;:)(")
            if cleaned and (rel, cleaned) not in hints:
                hints.append((rel, cleaned))
    return hints


def build_clause_versions(
    raw_clauses: list[dict[str, Any]],
    lineage_edges: list[LineageEdge],
) -> list[dict[str, Any]]:
    """Materialize closed non-overlapping in_force intervals for every clause version.

    Any clause sharing a `clause_id` is ordered by `effective_from` and receives
    `superseded_on = next_version.effective_from`. Furthermore, document-level
    `supersedes` / `repeals` edges close target document clauses at the edge's
    `effective_from` date unless an earlier closing date already exists.
    """
    doc_closed_on: dict[str, date] = {}
    clause_closed_on: dict[str, date] = {}

    for edge in lineage_edges:
        if edge.relation_type in {"supersedes", "repeals"}:
            prev = doc_closed_on.get(edge.target_doc_id)
            if prev is None or edge.effective_from < prev:
                doc_closed_on[edge.target_doc_id] = edge.effective_from
        elif edge.relation_type == "amends":
            for cid in edge.affected_clauses:
                prev_c = clause_closed_on.get(cid)
                if prev_c is None or edge.effective_from < prev_c:
                    clause_closed_on[cid] = edge.effective_from

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in raw_clauses:
        copy = dict(row)
        grouped.setdefault(str(copy["clause_id"]), []).append(copy)

    result: list[dict[str, Any]] = []
    for _cid, versions in grouped.items():
        versions.sort(key=lambda item: date.fromisoformat(str(item["effective_from"])))
        for idx, item in enumerate(versions):
            eff = date.fromisoformat(str(item["effective_from"]))
            sup_val = item.get("superseded_on")
            sup_date = date.fromisoformat(str(sup_val)) if sup_val else None

            if idx + 1 < len(versions):
                next_eff = date.fromisoformat(str(versions[idx + 1]["effective_from"]))
                if sup_date is None or next_eff < sup_date:
                    sup_date = next_eff

            doc_cut = doc_closed_on.get(str(item["doc_id"]))
            if doc_cut is not None and doc_cut > eff and (sup_date is None or doc_cut < sup_date):
                sup_date = doc_cut

            cid_cut = clause_closed_on.get(str(item["clause_id"]))
            if cid_cut is not None and cid_cut > eff and (sup_date is None or cid_cut < sup_date):
                sup_date = cid_cut

            item["superseded_on"] = sup_date.isoformat() if sup_date else None
            result.append(item)

    result.sort(key=lambda item: (str(item["doc_id"]), str(item["clause_id"]), str(item["effective_from"])))
    return result
