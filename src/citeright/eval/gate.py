"""Holdout CI gate evaluator enforcing holdout.toml thresholds and frozen SHA-256 splits."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

from jsonschema import validate

from citeright.config import REPO_ROOT


def _latest_result(root: Path, suite: str) -> dict[str, Any] | None:
    candidates = sorted((root / "results" / suite).glob("*/results.json"))
    if not candidates:
        return None
    scored: list[tuple[str, float, str, dict[str, Any]]] = []
    for p in candidates:
        payload = dict(json.loads(p.read_text(encoding="utf-8")))
        scored.append((str(payload.get("timestamp", "")), p.stat().st_mtime, p.as_posix(), payload))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return scored[-1][3]


def verify_frozen_splits(root: Path) -> list[str]:
    """Verify eval/golden/dev.jsonl and test.jsonl against splits.sha256."""
    sha_file = root / "eval/golden/splits.sha256"
    if not sha_file.exists():
        return ["Missing eval/golden/splits.sha256"]

    errors: list[str] = []
    for raw_line in sha_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            errors.append(f"Malformed sha256 line: {line}")
            continue
        expected_hash, rel_name = parts[0], parts[-1]
        target = root / "eval/golden" / rel_name
        if not target.exists():
            errors.append(f"Missing frozen split file: {target}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected_hash:
            errors.append(f"SHA-256 mismatch for {rel_name}: expected {expected_hash}, got {actual}")
    return errors


def evaluate_release_gates(root: Path | None = None) -> dict[str, Any]:
    """Verify holdout.toml thresholds, frozen splits, ablation invariants, and evidence schema."""
    repo = root or REPO_ROOT
    cfg = tomllib.loads((repo / "holdout.toml").read_text(encoding="utf-8"))
    th = cfg["thresholds"]
    gs_cfg = cfg["golden_set"]
    ab_cfg = cfg["ablation"]

    checks: list[dict[str, Any]] = []
    failures: list[str] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "passed": ok, "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    split_errs = verify_frozen_splits(repo)
    record("frozen_splits_sha256", not split_errs, "; ".join(split_errs) if split_errs else "SHA-256 matched")

    dev_rows = [
        json.loads(ln)
        for ln in (repo / "eval/golden/dev.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    test_rows = [
        json.loads(ln)
        for ln in (repo / "eval/golden/test.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    all_gs = dev_rows + test_rows
    slices: dict[str, int] = {}
    for item in all_gs:
        sl = str(item["metadata"]["slice"])
        slices[sl] = slices.get(sl, 0) + 1

    total_n = len(all_gs)
    unans_ratio = slices.get("unanswerable", 0) / max(1, total_n)
    asof_ratio = slices.get("as_of", 0) / max(1, total_n)
    abroad_n = slices.get("abroad", 0)
    missing_slices = [s for s in gs_cfg["required_slices"] if slices.get(s, 0) <= 0]
    gs_ok = (
        total_n >= gs_cfg["total_min"]
        and len(dev_rows) >= gs_cfg["dev_min"]
        and len(test_rows) >= gs_cfg["test_min"]
        and unans_ratio >= gs_cfg["unanswerable_ratio_min"]
        and asof_ratio >= gs_cfg["as_of_ratio_min"]
        and gs_cfg["abroad_slice_min"] <= abroad_n <= gs_cfg["abroad_slice_max"]
        and not missing_slices
    )
    record(
        "golden_set_composition",
        gs_ok,
        f"total={total_n}, dev={len(dev_rows)}, test={len(test_rows)}, "
        f"unanswerable={unans_ratio:.3f}, as_of={asof_ratio:.3f}, abroad={abroad_n}, missing={missing_slices}",
    )

    probes = _latest_result(repo, "probes")
    if probes is None:
        record("cross_tenant_probes", False, "Missing results/probes/*/results.json")
    else:
        p_ok = (
            int(probes["leaks"]) <= th["cross_tenant_leaks_max"]
            and int(probes["n"]) >= th["probe_count_min"]
            and bool(probes["passed"])
        )
        record("cross_tenant_probes", p_ok, f"leaks={probes['leaks']}, n={probes['n']}")

    answer = _latest_result(repo, "answer")
    if answer is None:
        record("answer_eval", False, "Missing results/answer/*/results.json")
    else:
        r5 = float(answer["metrics"]["recall_at_5"]["mean"])
        fa = float(answer["metrics"]["faithfulness"]["mean"])
        slice_fails = [
            f"{k}(r5={v['recall_at_5']['mean']},fa={v['faithfulness']['mean']})"
            for k, v in answer.get("per_slice", {}).items()
            if float(v["recall_at_5"]["mean"]) < th["recall_at_5_min"]
            or float(v["faithfulness"]["mean"]) < th["faithfulness_min"]
        ]
        a_ok = r5 >= th["recall_at_5_min"] and fa >= th["faithfulness_min"] and not slice_fails
        record("answer_eval", a_ok, f"recall@5={r5}, faithfulness={fa}, slice_fails={slice_fails}")

    ablation = _latest_result(repo, "ablation")
    if ablation is None:
        record("ablation_ladder", False, "Missing results/ablation/*/results.json")
    else:
        arm_names = {a["arm"] for a in ablation["arms"]}
        missing_arms = [a for a in ab_cfg["required_arms"] if a not in arm_names]
        has_negative = any(float(a["delta_vs_hybrid_rrf"]) < 0.0 for a in ablation["arms"])
        ab_ok = not missing_arms and (not ab_cfg["require_negative_row_kept"] or has_negative)
        record("ablation_ladder", ab_ok, f"missing_arms={missing_arms}, has_negative={has_negative}")

    cost = _latest_result(repo, "cost")
    if cost is None:
        record("cost_budget", False, "Missing results/cost/*/results.json")
    else:
        val = float(cost["default_inr_per_answer"])
        record("cost_budget", val <= th["mean_cost_inr_max"], f"{val:.4f} INR <= {th['mean_cost_inr_max']}")

    bench = _latest_result(repo, "bench")
    if bench is None:
        record("latency_budget", False, "Missing results/bench/*/results.json")
    else:
        p95 = float(bench["overall"]["p95_s"])
        record(
            "latency_budget",
            p95 <= th["p95_latency_seconds_max"],
            f"p95={p95:.4f}s <= {th['p95_latency_seconds_max']}",
        )

    import re

    audit_path = repo / "docs/table-audit.md"
    if audit_path.exists():
        audit_text = audit_path.read_text(encoding="utf-8")
        pass_m = re.search(r"Verified passing structural checks:\s*\*\*(\d+)\*\*", audit_text)
        passed_tables = int(pass_m.group(1)) if pass_m else 0
        min_tables = int(th["annexure_tables_verified_min"])
        record(
            "annexure_table_audit",
            passed_tables >= min_tables,
            f"verified_tables={passed_tables} >= {min_tables}",
        )

    ev_path = repo / "evidence.json"
    schema_path = repo / "contracts/c8/evidence.schema.json"
    try:
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        validate(instance=ev, schema=schema)
        record("evidence_schema_c8", True, f"{len(ev.get('rows', []))} schema-valid rows")
    except Exception as exc:
        record("evidence_schema_c8", False, str(exc))

    return {"passed": not failures, "checks": checks, "failures": failures}


def run_gate_cli() -> int:
    """CLI entrypoint for `citeright gate`."""
    res = evaluate_release_gates()
    for chk in res["checks"]:
        tag = "PASS" if chk["passed"] else "FAIL"
        print(f"[gate:{tag}] {chk['name']}: {chk['detail']}")
    return 0 if res["passed"] else 1
