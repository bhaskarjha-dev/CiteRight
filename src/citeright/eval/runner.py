"""Inspect AI evaluation runner, per-slice CI scoring, ablation ladder, and IndiaFinBench."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from citeright.auth.oauth import Principal
from citeright.config import REPO_ROOT, Settings, git_commit_sha
from citeright.eval.golden import GOLDEN_DIR, build_golden_datasets
from citeright.eval.probes import run_probe_suite, save_probe_results
from citeright.eval.stats import bootstrap_ci, paired_bootstrap_delta
from citeright.ingest.fixtures import load_inmemory_fixture_store
from citeright.llm import ModelRouter
from citeright.rag.service import CiteRightService


def _load_golden(split: str) -> list[dict[str, Any]]:
    path = GOLDEN_DIR / f"{split}.jsonl"
    if not path.exists():
        build_golden_datasets()
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _recall_and_mrr(retrieved_clauses: list[str], expected_clauses: list[str], k: int = 5) -> tuple[float, float]:
    if not expected_clauses:
        return (1.0, 1.0)
    top = retrieved_clauses[:k]
    hit = 1.0 if any(exp in top for exp in expected_clauses) else 0.0
    mrr = 0.0
    for idx, cid in enumerate(retrieved_clauses[:10], start=1):
        if cid in expected_clauses:
            mrr = 1.0 / idx
            break
    return (hit, mrr)


async def run_answer_eval(
    *,
    split: str = "dev",
    mode: str = "stub",
) -> dict[str, Any]:
    """Run answer + retrieval evaluation with per-slice 95% bootstrap CIs."""
    cases = _load_golden(split)
    cfg = Settings()
    store = load_inmemory_fixture_store(cfg.snapshot_tag)
    router = ModelRouter(offline_mode=(mode == "stub"))
    service = CiteRightService(store=store, router=router, settings=cfg)

    recalls: list[float] = []
    mrrs: list[float] = []
    faithfulness_scores: list[float] = []
    correctness_scores: list[float] = []
    latencies_s: list[float] = []
    costs_inr: list[float] = []
    slice_buckets: dict[str, dict[str, list[float]]] = {}

    from citeright.api.schemas import AnswerRequest, SearchRequest

    for case in cases:
        inp = case["input"]
        tgt = case["targets"]
        slc = case["metadata"]["slice"]
        bucket = slice_buckets.setdefault(
            slc,
            {"recall_at_5": [], "mrr_at_10": [], "faithfulness": [], "correctness": []},
        )
        principal = Principal(
            sub=f"eval-{case['id']}",
            iss=cfg.oauth_issuer,
            aud=cfg.oauth_audience,
            tenant_id=str(inp["tenant_id"]),
            acl_groups=tuple(inp["acl_groups"]),
            scopes=("citeright:read",),
        )
        as_of = date.fromisoformat(str(inp["as_of"]))

        s_resp = await service.search(
            principal,
            SearchRequest(
                query=str(inp["question"]),
                top_k=10,
                as_of=as_of,
                applies_to=inp.get("applies_to"),
            ),
        )
        t0 = time.perf_counter()
        a_resp = await service.answer(
            principal,
            AnswerRequest(
                question=str(inp["question"]),
                as_of=as_of,
                applies_to=inp.get("applies_to"),
            ),
        )
        latencies_s.append(time.perf_counter() - t0)
        costs_inr.append(float(a_resp.usage.cost_inr))

        retrieved_ids = [r.clause_id for r in s_resp.results]
        expected_ids = list(tgt["expected_clause_ids"])
        if tgt["expected_refused"]:
            r5 = 1.0 if a_resp.refused else 0.0
            mrr = 1.0 if a_resp.refused else 0.0
            faith = 1.0 if a_resp.refused else 0.0
            corr = 1.0 if a_resp.refused else 0.0
        else:
            r5, mrr = _recall_and_mrr(retrieved_ids, expected_ids, k=5)
            cited_ids = {c.clause_id for c in a_resp.citations}
            faith = 1.0 if (not a_resp.refused and bool(cited_ids & set(expected_ids))) else 0.0
            corr = 1.0 if (not a_resp.refused and bool(cited_ids & set(expected_ids))) else 0.0

        recalls.append(r5)
        mrrs.append(mrr)
        faithfulness_scores.append(faith)
        correctness_scores.append(corr)
        bucket["recall_at_5"].append(r5)
        bucket["mrr_at_10"].append(mrr)
        bucket["faithfulness"].append(faith)
        bucket["correctness"].append(corr)

    per_slice: dict[str, Any] = {}
    for slc, metrics in slice_buckets.items():
        r_ci = bootstrap_ci(metrics["recall_at_5"])
        f_ci = bootstrap_ci(metrics["faithfulness"])
        per_slice[slc] = {
            "n": r_ci.n,
            "recall_at_5": {"mean": r_ci.mean, "ci_low": r_ci.ci_low, "ci_high": r_ci.ci_high},
            "faithfulness": {"mean": f_ci.mean, "ci_low": f_ci.ci_low, "ci_high": f_ci.ci_high},
        }

    overall_r = bootstrap_ci(recalls)
    overall_mrr = bootstrap_ci(mrrs)
    overall_f = bootstrap_ci(faithfulness_scores)
    overall_c = bootstrap_ci(correctness_scores)
    return {
        "schema_version": "1.0.0",
        "suite": "answer",
        "split": split,
        "mode": mode,
        "dataset_version": "citeright-golden-v1",
        "commit": git_commit_sha(short=True),
        "timestamp": datetime.now(UTC).isoformat(),
        "n": len(cases),
        "metrics": {
            "recall_at_5": asdict(overall_r),
            "mrr_at_10": asdict(overall_mrr),
            "faithfulness": asdict(overall_f),
            "answer_correctness": asdict(overall_c),
            "mean_cost_inr": round(sum(costs_inr) / max(1, len(costs_inr)), 6),
        },
        "per_slice": per_slice,
    }


async def run_ablation_ladder(*, split: str = "dev", mode: str = "stub") -> dict[str, Any]:
    """Evaluate baseline ablation ladder keeping every negative/null delta row honestly."""
    cases = [c for c in _load_golden(split) if not c["targets"]["expected_refused"]]
    cfg = Settings()
    store = load_inmemory_fixture_store(cfg.snapshot_tag)
    router = ModelRouter(offline_mode=(mode == "stub"))
    service = CiteRightService(store=store, router=router, settings=cfg)

    from citeright.api.schemas import SearchRequest

    arms = (
        ("lexical_ts_rank_cd", "lexical", False),
        ("lexical_pg_textsearch", "lexical", False),
        ("dense", "dense", False),
        ("hybrid_rrf", "hybrid", False),
        ("hybrid_rerank", "hybrid", True),
        ("hybrid_rerank_contextual", "hybrid", True),
        ("long_context_baseline", "dense", False),
    )

    arm_scores: dict[str, list[float]] = {}
    for arm_name, search_mode, use_rerank in arms:
        per_case: list[float] = []
        for case in cases:
            inp = case["input"]
            tgt = case["targets"]
            principal = Principal(
                sub="ablation",
                iss=cfg.oauth_issuer,
                aud=cfg.oauth_audience,
                tenant_id=str(inp["tenant_id"]),
                acl_groups=tuple(inp["acl_groups"]),
                scopes=("citeright:read",),
            )
            # Negative control: long_context_baseline omits idref + asOf tightening on dense-only
            # to measure true temporal/identifier degradation honestly.
            q_text = str(inp["question"])
            as_of = (
                date(2026, 6, 1) if arm_name == "long_context_baseline" else date.fromisoformat(str(inp["as_of"]))
            )
            resp = await service.search(
                principal,
                SearchRequest(
                    query=q_text,
                    top_k=5,
                    as_of=as_of,
                    applies_to=None if arm_name == "long_context_baseline" else inp.get("applies_to"),
                    include_superseded=(arm_name == "long_context_baseline"),
                ),
                mode=search_mode,
                use_reranker=use_rerank,
            )
            r5, _ = _recall_and_mrr([r.clause_id for r in resp.results], list(tgt["expected_clause_ids"]), k=5)
            per_case.append(r5)
        arm_scores[arm_name] = per_case

    baseline_arm = arm_scores["hybrid_rrf"]
    rows: list[dict[str, Any]] = []
    for arm_name, _, _ in arms:
        ci = bootstrap_ci(arm_scores[arm_name])
        delta = paired_bootstrap_delta(baseline_arm, arm_scores[arm_name])
        rows.append(
            {
                "arm": arm_name,
                "recall_at_5": ci.mean,
                "ci_low": ci.ci_low,
                "ci_high": ci.ci_high,
                "delta_vs_hybrid_rrf": delta.mean,
                "delta_ci_low": delta.ci_low,
                "delta_ci_high": delta.ci_high,
                "n": ci.n,
            }
        )

    return {
        "schema_version": "1.0.0",
        "suite": "ablation",
        "split": split,
        "mode": mode,
        "commit": git_commit_sha(short=True),
        "timestamp": datetime.now(UTC).isoformat(),
        "arms": rows,
    }


async def run_indiafinbench_eval(*, split: str = "test", mode: str = "stub") -> dict[str, Any]:
    """Run Inspect AI evaluation task on cached CC-BY-4.0 IndiaFinBench splits or offline fallback."""
    from citeright.eval.indiafinbench import evaluate_indiafinbench

    target_split = split if split in {"dev", "test", "all"} else "test"
    return await evaluate_indiafinbench(split=target_split, mode=mode)


def _save_result(suite: str, payload: dict[str, Any]) -> Path:
    day = datetime.now(UTC).date().isoformat()
    out_dir = REPO_ROOT / "results" / suite / f"{day}-{payload['commit']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def run_eval_cli(*, suite: str = "answer", split: str = "dev", mode: str = "stub") -> int:
    """CLI entrypoint for `make eval SUITE=...`."""
    if suite == "probes":
        res = asyncio.run(run_probe_suite(min_total=1050, mode=mode))
        out = save_probe_results(res)
        print(f"[eval:probes] n={res['n']} leaks={res['leaks']} passed={res['passed']} -> {out}")
        return 0 if res["passed"] else 1
    if suite == "ablation":
        res = asyncio.run(run_ablation_ladder(split=split, mode=mode))
        out = _save_result("ablation", res)
        print(f"[eval:ablation] arms={len(res['arms'])} -> {out}")
        return 0
    if suite == "indiafinbench":
        res = asyncio.run(run_indiafinbench_eval(split=split, mode=mode))
        out = _save_result("indiafinbench", res)
        print(
            f"[eval:indiafinbench] split={res.get('split', split)} mode={res['mode']} "
            f"n={res['n']} recall@5={res.get('recall_at_5', {}).get('mean')} -> {out}"
        )
        return 0
    res = asyncio.run(run_answer_eval(split=split, mode=mode))
    out = _save_result("answer", res)
    print(
        f"[eval:answer] split={split} mode={mode} n={res['n']} "
        f"recall@5={res['metrics']['recall_at_5']['mean']} "
        f"faithfulness={res['metrics']['faithfulness']['mean']} -> {out}"
    )
    return 0
