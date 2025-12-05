"""Contract tests for C1 manifests and initial OpenAPI 3.1 endpoints."""

from __future__ import annotations

import json

from fastapi import FastAPI
from jsonschema import validate

from citeright.config import REPO_ROOT
from citeright.ingest.fixtures import write_c1_fixtures


def test_c1_manifest_fixtures_validate_against_schema() -> None:
    p1, p2 = write_c1_fixtures()
    schema = json.loads((REPO_ROOT / "contracts/c1/manifest.schema.json").read_text(encoding="utf-8"))
    for manifest_path in (p1, p2):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate(instance=manifest, schema=schema)
        assert len(manifest["tenants"]) == 5


def test_c3_openapi_initial_search_and_sse_paths(offline_app: FastAPI) -> None:
    spec = offline_app.openapi()
    assert spec["openapi"].startswith("3.1.")
    for required_path in ("/v1/search", "/healthz", "/readyz", "/sse", "/messages"):
        assert required_path in spec["paths"]
