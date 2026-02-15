"""Hygiene, gate configuration, and prose compliance checks."""

from __future__ import annotations

import tomllib
from pathlib import Path

from citeright.config import REPO_ROOT
from citeright.hygiene import check_hygiene


def test_repo_hygiene_clean() -> None:
    errors = check_hygiene(REPO_ROOT)
    assert errors == []


def test_holdout_gate_config_thresholds() -> None:
    cfg = tomllib.loads((REPO_ROOT / "holdout.toml").read_text(encoding="utf-8"))
    th = cfg["thresholds"]
    assert th["recall_at_5_min"] == 0.85
    assert th["faithfulness_min"] == 0.90
    assert th["p95_latency_seconds_max"] == 2.5
    assert th["mean_cost_inr_max"] == 0.50
    assert th["cross_tenant_leaks_max"] == 0
    assert th["probe_count_min"] >= 1000
    assert th["annexure_tables_verified_min"] >= 30


def test_public_docs_free_of_private_or_prohibited_markers() -> None:
    forbidden = ("CONTRACT.md", ".spec/", "my-career", "Kramak", "\u2014", "\u2192")
    targets: list[Path] = [REPO_ROOT / "README.md", REPO_ROOT / "NOTICE"]
    targets.extend(sorted((REPO_ROOT / "docs").rglob("*.md")))
    for path in targets:
        if not path.exists():
            continue
        txt = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in txt, f"Found forbidden token {needle!r} in {path}"
