"""Offline corpus ingestion, Docling parsing, two-table supersession graph, and 5-firm seeding."""

from citeright.ingest.supersession import LineageEdge, build_clause_versions, extract_lineage_hints
from citeright.ingest.tenants import SyntheticFirmSpec, build_synthetic_tenants

__all__ = [
    "LineageEdge",
    "SyntheticFirmSpec",
    "build_clause_versions",
    "build_synthetic_tenants",
    "extract_lineage_hints",
]
