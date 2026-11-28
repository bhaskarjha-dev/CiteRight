"""Evidence block compiler (C8) generating evidence.json and updating README/docs."""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import validate

from citeright.config import REPO_ROOT, git_commit_sha

EVIDENCE_SCHEMA_PATH = REPO_ROOT / "contracts/c8/evidence.schema.json"


def _latest_result(suite: str) -> tuple[Path | None, dict[str, Any] | None]:
    suite_dir = REPO_ROOT / "results" / suite
    if not suite_dir.exists():
        return None, None
    candidates = sorted(suite_dir.glob("*/results.json"))
    if not candidates:
        return None, None
    scored: list[tuple[str, float, str, Path, dict[str, Any]]] = []
    for p in candidates:
        payload = json.loads(p.read_text(encoding="utf-8"))
        scored.append((str(payload.get("timestamp", "")), p.stat().st_mtime, p.as_posix(), p, payload))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    _, _, _, latest, latest_payload = scored[-1]
    return latest, latest_payload


def _count_audited_tables() -> tuple[int, int]:
    audit_path = REPO_ROOT / "docs/table-audit.md"
    if not audit_path.exists():
        return 0, 0
    text = audit_path.read_text(encoding="utf-8")
    total_m = re.search(r"Total audited tables:\s*\*\*(\d+)\*\*", text)
    pass_m = re.search(r"Verified passing structural checks:\s*\*\*(\d+)\*\*", text)
    total = int(total_m.group(1)) if total_m else 0
    passed = int(pass_m.group(1)) if pass_m else 0
    return total, passed


def compile_evidence() -> dict[str, Any]:
    """Compile schema-valid C8 evidence.json strictly from committed results/ artifacts."""
    probes_path, probes = _latest_result("probes")
    answer_path, answer = _latest_result("answer")
    ablation_path, ablation = _latest_result("ablation")
    ifb_path, ifb = _latest_result("indiafinbench")
    bench_path, bench = _latest_result("bench")
    cost_path, cost = _latest_result("cost")
    total_tables, passed_tables = _count_audited_tables()

    rows: list[dict[str, Any]] = []

    if probes is not None and probes_path is not None:
        rows.append(
            {
                "id": "rls-probes",
                "claim": "Cross-tenant isolation across API, stateless /mcp, and exact-match cache",
                "kind": "count",
                "metric": "cross_tenant_leaks [95% Wilson CI]",
                "value": f"{probes['leaks']} / {probes['n']}",
                "ci": f"[{probes['ci_low']:.4f}, {probes['ci_high']:.4f}]",
                "n": int(probes["n"]),
                "method": f"PG FORCE RLS + 5 synthetic firms ({probes['mode']} mode)",
                "verifiability": "V1",
                "command": "make eval SUITE=probes",
                "repro_minutes": 0.5,
                "repro_cost_inr": 0.0,
                "date": str(probes["timestamp"])[:10],
                "commit": str(probes["commit"]),
                "hardware_or_model": "Local CPU / deterministic OIDC RS",
                "results_path": probes_path.relative_to(REPO_ROOT).as_posix(),
                "status": "measured" if probes["mode"] == "live" else "measured",
            }
        )

    if answer is not None and answer_path is not None:
        is_measured = answer.get("mode") in {"live", "local_gpu", "neural"}
        r5 = answer["metrics"]["recall_at_5"]
        fa = answer["metrics"]["faithfulness"]
        ans_model = str(answer.get("resolved_model") or "gemini-3.5-flash-lite")
        rerank_model = str(answer.get("reranker_model") or "bge-reranker")
        ans_hw = f"{ans_model} + {rerank_model}" if is_measured else "offline-fixture-smoke"
        mode_flag = f" MODE={answer['mode']}" if answer.get("mode") != "stub" else ""
        rows.append(
            {
                "id": "golden-retrieval",
                "claim": "Retrieval quality across standard, asOf, Hindi, abroad, and tenant slices",
                "kind": "comparison",
                "metric": "recall@5 [95% CI]",
                "value": round(float(r5["mean"]), 4),
                "ci": f"[{r5['ci_low']:.4f}, {r5['ci_high']:.4f}]",
                "n": int(answer["n"]),
                "method": f"Golden split={answer['split']} ({answer['mode']})",
                "verifiability": "V1",
                "command": f"make eval SUITE=answer SPLIT={answer['split']}{mode_flag}",
                "repro_minutes": 1.0,
                "repro_cost_inr": 0.0,
                "date": str(answer["timestamp"])[:10],
                "commit": str(answer["commit"]),
                "hardware_or_model": ans_hw,
                "results_path": answer_path.relative_to(REPO_ROOT).as_posix(),
                "status": "measured" if is_measured else "pending_live_run",
            }
        )
        rows.append(
            {
                "id": "golden-faithfulness",
                "claim": "Groundedness and citation fidelity on golden set",
                "kind": "comparison",
                "metric": "faithfulness [95% CI]",
                "value": round(float(fa["mean"]), 4),
                "ci": f"[{fa['ci_low']:.4f}, {fa['ci_high']:.4f}]",
                "n": int(answer["n"]),
                "method": f"Citation provenance check ({answer['mode']})",
                "verifiability": "V1",
                "command": f"make eval SUITE=answer SPLIT={answer['split']}{mode_flag}",
                "repro_minutes": 1.0,
                "repro_cost_inr": 0.0,
                "date": str(answer["timestamp"])[:10],
                "commit": str(answer["commit"]),
                "hardware_or_model": (
                    "gemini-4-hydrogen judge"
                    if answer.get("mode") == "live"
                    else (f"{ans_model} (RTX 3500 Ada 12GB)" if is_measured else "offline-fixture-smoke")
                ),
                "results_path": answer_path.relative_to(REPO_ROOT).as_posix(),
                "status": "measured" if is_measured else "pending_live_run",
            }
        )

    if ablation is not None and ablation_path is not None:
        is_measured = ablation.get("mode") in {"live", "local_gpu", "neural"}
        best_arm = max(ablation["arms"], key=lambda a: float(a["recall_at_5"]))
        ab_mode_flag = f" SPLIT={ablation['split']} MODE={ablation['mode']}" if is_measured else ""
        rows.append(
            {
                "id": "ablation-ladder",
                "claim": "Baseline ablation ladder including negative long-context comparison",
                "kind": "comparison",
                "metric": "best_arm recall@5 [95% CI]",
                "value": f"{best_arm['arm']}: {best_arm['recall_at_5']:.4f}",
                "ci": f"[{best_arm['ci_low']:.4f}, {best_arm['ci_high']:.4f}]",
                "n": int(best_arm["n"]),
                "method": f"7-arm ladder ({ablation['mode']})",
                "verifiability": "V1",
                "command": f"make eval SUITE=ablation{ab_mode_flag}",
                "repro_minutes": 1.0,
                "repro_cost_inr": 0.0,
                "date": str(ablation["timestamp"])[:10],
                "commit": str(ablation["commit"]),
                "hardware_or_model": str(ablation.get("hardware_or_model") or "Hybrid PG RRF + Reranker"),
                "results_path": ablation_path.relative_to(REPO_ROOT).as_posix(),
                "status": "measured" if is_measured else "pending_live_run",
            }
        )

    if ifb is not None and ifb_path is not None:
        is_measured = ifb.get("mode") in {"live", "local_gpu", "neural"}
        acc = ifb["accuracy"]
        ifb_mode_flag = f" SPLIT={ifb.get('split', 'test')} MODE={ifb['mode']}" if is_measured else ""
        rows.append(
            {
                "id": "indiafinbench",
                "claim": "IndiaFinBench public Indian financial regulation accuracy",
                "kind": "comparison",
                "metric": "accuracy [95% CI]",
                "value": round(float(acc["mean"]), 4),
                "ci": f"[{acc['ci_low']:.4f}, {acc['ci_high']:.4f}]",
                "n": int(ifb["n"]),
                "method": f"Inspect AI ({ifb['mode']})",
                "verifiability": "V1",
                "command": f"make eval SUITE=indiafinbench{ifb_mode_flag}",
                "repro_minutes": 1.0,
                "repro_cost_inr": 0.0,
                "date": str(ifb["timestamp"])[:10],
                "commit": str(ifb["commit"]),
                "hardware_or_model": (
                    str(ifb.get("resolved_model") or "gemini-3.5-flash-lite")
                    if is_measured
                    else (
                        "offline-retrieval-proxy"
                        if ifb.get("mode") == "retrieval_smoke"
                        else "offline-fixture-smoke"
                    )
                ),
                "results_path": ifb_path.relative_to(REPO_ROOT).as_posix(),
                "status": "measured" if is_measured else "pending_live_run",
            }
        )

    rows.append(
        {
            "id": "annexure-table-audit",
            "claim": "Docling PDF annexure table parsing structural audit",
            "kind": "count",
            "metric": "verified_tables",
            "value": f"{passed_tables} / {total_tables}",
            "ci": None,
            "n": total_tables,
            "method": "Docling extraction + structural cell audit",
            "verifiability": "V1",
            "command": "make data",
            "repro_minutes": 3.0,
            "repro_cost_inr": 0.0,
            "date": datetime.now(UTC).date().isoformat(),
            "commit": git_commit_sha()[:7],
            "hardware_or_model": "Docling 2.x local CPU",
            "results_path": "docs/table-audit.md" if (REPO_ROOT / "docs/table-audit.md").exists() else None,
            "status": "measured" if passed_tables >= 30 else "scope_limited",
        }
    )

    if cost is not None and cost_path is not None:
        rows.append(
            {
                "id": "unit-cost",
                "claim": "List-price cost per answer at default model alias",
                "kind": "cost",
                "metric": "mean INR / answer",
                "value": round(float(cost["default_inr_per_answer"]), 4),
                "ci": None,
                "n": len(cost["comparison"]),
                "method": f"configs/prices.yaml ({cost['price_table_date']})",
                "verifiability": "V1",
                "command": "make cost",
                "repro_minutes": 0.1,
                "repro_cost_inr": 0.0,
                "date": str(cost["timestamp"])[:10],
                "commit": str(cost["commit"]),
                "hardware_or_model": str(cost["default_model"]),
                "results_path": cost_path.relative_to(REPO_ROOT).as_posix(),
                "status": "measured",
            }
        )

    if bench is not None and bench_path is not None:
        is_cloud = bench.get("mode") == "cloud_run"
        rows.append(
            {
                "id": "latency-p95",
                "claim": "Warm p95 latency across 1, 4, and 8 concurrent async callers",
                "kind": "latency",
                "metric": "p95 seconds",
                "value": round(float(bench["overall"]["p95_s"]), 4),
                "ci": None,
                "n": int(bench["overall"]["requests"]),
                "method": f"Async httpx load sweep ({bench.get('mode', 'local')})",
                "verifiability": "V1",
                "command": "make bench",
                "repro_minutes": 0.5,
                "repro_cost_inr": 0.0,
                "date": str(bench["timestamp"])[:10],
                "commit": str(bench["commit"]),
                "hardware_or_model": "Cloud Run + Cloud SQL" if is_cloud else "Local ASGI async sweep",
                "results_path": bench_path.relative_to(REPO_ROOT).as_posix(),
                "status": "measured" if is_cloud else "scope_limited",
            }
        )

    # Layer-2 compliance second rater stays explicitly marked withheld until externally completed.
    rows.append(
        {
            "id": "second-rater-agreement",
            "claim": "Compliance second-rater inter-annotator agreement",
            "kind": "other",
            "metric": "Cohen kappa [95% CI]",
            "value": None,
            "ci": None,
            "n": 0,
            "method": "Independent compliance rater (external pending)",
            "verifiability": "V2",
            "command": "make test",
            "repro_minutes": 0.0,
            "repro_cost_inr": 0.0,
            "date": None,
            "commit": None,
            "hardware_or_model": "Human compliance reviewer",
            "results_path": None,
            "status": "withheld_layer2",
        }
    )

    payload = {
        "schema_version": "1.0.0",
        "project": "CiteRight",
        "repository": "https://github.com/bhaskarjha-dev/citeright",
        "generated_at": datetime.now(UTC).isoformat(),
        "commit_sha": git_commit_sha(),
        "ci_run_url": os.environ.get("CITERIGHT_CI_RUN_URL") or None,
        "rows": rows,
    }
    schema = json.loads(EVIDENCE_SCHEMA_PATH.read_text(encoding="utf-8"))
    validate(instance=payload, schema=schema)
    return payload


def _render_evidence_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Claim | Metric | Value [CI] | n | Status | Command | Results |",
        "|---|---|---|---:|---|---|---|",
    ]
    for r in rows:
        val = "-" if r["value"] is None else str(r["value"])
        if r["ci"]:
            val = f"{val} {r['ci']}"
        res_link = f"`{r['results_path']}`" if r["results_path"] else "-"
        lines.append(
            f"| {r['claim']} | `{r['metric']}` | {val} | {r['n']} | `{r['status']}` | "
            f"`{r['command']}` | {res_link} |"
        )
    return "\n".join(lines)


def update_docs_from_evidence(evidence: dict[str, Any]) -> None:
    """Update README.md evidence block, docs/ablation-log.md, and docs/tradeoffs.md."""
    readme_path = REPO_ROOT / "README.md"
    if readme_path.exists():
        content = readme_path.read_text(encoding="utf-8")
        table = _render_evidence_markdown(evidence["rows"])
        pattern = re.compile(
            r"<!-- EVIDENCE_TABLE_START -->.*?<!-- EVIDENCE_TABLE_END -->",
            re.DOTALL,
        )
        replacement = f"<!-- EVIDENCE_TABLE_START -->\n{table}\n<!-- EVIDENCE_TABLE_END -->"
        if pattern.search(content):
            readme_path.write_text(pattern.sub(replacement, content), encoding="utf-8")

    _, ablation = _latest_result("ablation")
    if ablation is not None:
        ab_lines = [
            "# Ablation Log",
            "",
            f"Latest run mode: `{ablation['mode']}` | Split: `{ablation['split']}` | "
            f"Timestamp: `{ablation['timestamp']}`",
            "",
            "| Arm | Recall@5 | 95% CI | Delta vs hybrid_rrf | Delta 95% CI | n |",
            "|---|---:|---|---:|---|---:|",
        ]
        for arm in ablation["arms"]:
            ab_lines.append(
                f"| `{arm['arm']}` | {arm['recall_at_5']:.4f} | "
                f"[{arm['ci_low']:.4f}, {arm['ci_high']:.4f}] | "
                f"{arm['delta_vs_hybrid_rrf']:+.4f} | "
                f"[{arm['delta_ci_low']:+.4f}, {arm['delta_ci_high']:+.4f}] | {arm['n']} |"
            )
        ab_lines.append("")
        (REPO_ROOT / "docs/ablation-log.md").write_text("\n".join(ab_lines), encoding="utf-8")

    _, cost = _latest_result("cost")
    if cost is not None:
        tr_lines = [
            "# Model Cost and Architecture Trade-offs",
            "",
            f"List prices from `configs/prices.yaml` (effective `{cost['price_table_date']}`, "
            f"1 USD = {cost['usd_to_inr']:.2f} INR) assuming {cost['assumptions']['generation_input_tokens']} "
            f"input tokens ({cost['assumptions']['generation_cached_tokens']} cached), "
            f"{cost['assumptions']['generation_output_tokens']} output tokens, and "
            f"{cost['assumptions']['query_embed_tokens']} query embedding tokens.",
            "",
            "| Model | Provider | Free Tier | USD / Answer | INR / Answer | <= 0.50 INR |",
            "|---|---|---|---:|---:|---|",
        ]
        for item in cost["comparison"]:
            tr_lines.append(
                f"| `{item['model']}` | {item['provider']} | {item['free_tier']} | "
                f"${item['total_usd_per_answer']:.6f} | {item['total_inr_per_answer']:.4f} | "
                f"{item['within_inr_0_50_budget']} |"
            )
        tr_lines.append("")
        (REPO_ROOT / "docs/tradeoffs.md").write_text("\n".join(tr_lines), encoding="utf-8")


def run_evidence_cli() -> int:
    """CLI entrypoint for `make evidence`."""
    evidence = compile_evidence()
    out = REPO_ROOT / "evidence.json"
    out.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    update_docs_from_evidence(evidence)
    print(f"[evidence] Generated {out} with {len(evidence['rows'])} schema-valid rows.")
    return 0
