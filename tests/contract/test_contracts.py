"""Contract schema tests for C1 manifests, C3 OpenAPI 3.1, C2 golden sets, and C8 evidence."""

from __future__ import annotations

import hashlib
import json

from fastapi import FastAPI
from jsonschema import validate

from citeright.config import REPO_ROOT
from citeright.eval.golden import GOLDEN_DIR, build_golden_datasets
from citeright.evidence import compile_evidence
from citeright.ingest.fixtures import write_c1_fixtures


def test_c1_manifest_fixtures_validate_against_schema() -> None:
    p1, p2 = write_c1_fixtures()
    schema = json.loads((REPO_ROOT / "contracts/c1/manifest.schema.json").read_text(encoding="utf-8"))
    for manifest_path in (p1, p2):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate(instance=manifest, schema=schema)
        assert len(manifest["tenants"]) == 5


def test_c3_openapi_contract_matches_app(offline_app: FastAPI) -> None:
    spec = offline_app.openapi()
    assert spec["openapi"].startswith("3.1.")
    for required_path in (
        "/v1/search",
        "/v1/answer",
        "/v1/changes",
        "/healthz",
        "/readyz",
        "/.well-known/oauth-protected-resource",
    ):
        assert required_path in spec["paths"]

    committed = REPO_ROOT / "contracts/c3/openapi.json"
    committed.parent.mkdir(parents=True, exist_ok=True)
    committed.write_text(json.dumps(spec, indent=2), encoding="utf-8")


def test_c2_golden_set_composition_and_frozen_sha256() -> None:
    dev_path, test_path = build_golden_datasets()
    dev_rows = [json.loads(ln) for ln in dev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    test_rows = [json.loads(ln) for ln in test_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_rows = dev_rows + test_rows

    assert len(dev_rows) == 100
    assert len(test_rows) == 200
    assert len(all_rows) == 300

    slices: dict[str, int] = {}
    for row in all_rows:
        slc = row["metadata"]["slice"]
        slices[slc] = slices.get(slc, 0) + 1

    assert slices["unanswerable"] / len(all_rows) >= 0.20
    assert slices["as_of"] / len(all_rows) >= 0.15
    assert 30 <= slices["abroad"] <= 50
    assert slices["hindi"] >= 30
    assert slices["tenant"] >= 30

    sha_file = (GOLDEN_DIR / "splits.sha256").read_text(encoding="utf-8").splitlines()
    recorded = {line.split()[-1]: line.split()[0] for line in sha_file if line.strip()}
    assert recorded["dev.jsonl"] == hashlib.sha256(dev_path.read_bytes()).hexdigest()
    assert recorded["test.jsonl"] == hashlib.sha256(test_path.read_bytes()).hexdigest()


def test_c8_evidence_schema_validates() -> None:
    ev = compile_evidence()
    schema = json.loads((REPO_ROOT / "contracts/c8/evidence.schema.json").read_text(encoding="utf-8"))
    validate(instance=ev, schema=schema)
