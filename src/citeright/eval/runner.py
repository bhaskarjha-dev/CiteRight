"""Inspect AI evaluation runner, per-slice CI scoring, ablation ladder, and IndiaFinBench."""

from __future__ import annotations

import asyncio
import json
import os
import re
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
from citeright.ingest.fixtures import load_inmemory_fixture_store, load_inmemory_snapshot_store
from citeright.llm import ModelRouter, get_local_onnx_embedder
from citeright.rag.service import CiteRightService
from citeright.rerank import build_reranker

_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "under",
        "must",
        "shall",
        "into",
        "every",
        "once",
        "within",
        "least",
        "not",
        "less",
        "than",
        "are",
        "was",
        "were",
        "all",
        "any",
        "have",
        "has",
    }
)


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


def _resolve_snapshot_dir(snapshot: str | None) -> Path | None:
    snap_root = REPO_ROOT / "data/snapshots"
    if snapshot:
        explicit = snap_root / snapshot
        if (explicit / "manifest.json").exists() and (explicit / "clauses.jsonl").exists():
            return explicit
        return None
    if not snap_root.exists():
        return None
    candidates = sorted(
        d
        for d in snap_root.iterdir()
        if d.is_dir() and (d / "manifest.json").exists() and (d / "clauses.jsonl").exists()
    )
    return candidates[-1] if candidates else None


def _build_eval_service(
    *,
    cfg: Settings,
    mode: str,
    snapshot: str | None = None,
) -> tuple[CiteRightService, str, str, str, str]:
    is_stub = mode == "stub"
    snap_dir = None if is_stub else _resolve_snapshot_dir(snapshot)
    use_local_emb = not is_stub and (
        mode in {"local_gpu", "neural"}
        or os.environ.get("CITERIGHT_USE_LOCAL_EMBED") == "1"
        or get_local_onnx_embedder() is not None
    )
    if snap_dir is not None:
        store = load_inmemory_snapshot_store(snap_dir, use_local_embed=use_local_emb)
        snap_tag = store._snapshot_tag  # noqa: SLF001
    else:
        store = load_inmemory_fixture_store(cfg.snapshot_tag, use_local_embed=use_local_emb)
        snap_tag = cfg.snapshot_tag

    router = ModelRouter(offline_mode=is_stub, use_local_embed=use_local_emb)
    reranker = build_reranker("lexical" if is_stub else "onnx")
    model_alias = "local-gpu" if mode == "local_gpu" else "chat-default"
    embed_name = (
        "multilingual-e5-base-onnx"
        if (use_local_emb and get_local_onnx_embedder() is not None)
        else ("gemini-embedding-2-offline-stub" if is_stub else router.aliases["embed"].primary.model)
    )
    return (
        CiteRightService(store=store, router=router, reranker=reranker, settings=cfg),
        model_alias,
        snap_tag,
        embed_name,
        reranker.model_name,
    )


def _reference_overlap_score(answer: str, reference: str) -> float:
    ref_tokens = [t for t in _TOKEN_RE.findall(reference.lower()) if len(t) > 1 and t not in _STOPWORDS]
    if not ref_tokens:
        return 1.0
    ans_lower = answer.lower()
    ans_tokens = set(_TOKEN_RE.findall(ans_lower))
    matched = sum(1 for tok in ref_tokens if tok in ans_tokens or tok in ans_lower)
    return round(matched / len(ref_tokens), 4)


async def run_answer_eval(
    *,
    split: str = "dev",
    mode: str = "stub",
    snapshot: str | None = None,
) -> dict[str, Any]:
    """Run answer + retrieval evaluation with per-slice 95% bootstrap CIs."""
    cases = _load_golden(split)
    cfg = Settings()
    service, model_alias, snap_tag, embed_name, reranker_name = _build_eval_service(
        cfg=cfg, mode=mode, snapshot=snapshot
    )

    from citeright.api.schemas import AnswerRequest, SearchRequest

    conc = max(1, int(os.environ.get("CITERIGHT_LOCAL_LLM_CONCURRENCY", "4"))) if mode == "local_gpu" else 1
    sem = asyncio.Semaphore(conc)

    async def eval_one(case: dict[str, Any]) -> dict[str, Any]:
        inp = case["input"]
        tgt = case["targets"]
        slc = str(case["metadata"]["slice"])
        principal = Principal(
            sub=f"eval-{case['id']}",
            iss=cfg.oauth_issuer,
            aud=cfg.oauth_audience,
            tenant_id=str(inp["tenant_id"]),
            acl_groups=tuple(inp["acl_groups"]),
            scopes=("citeright:read",),
        )
        as_of = date.fromisoformat(str(inp["as_of"]))
        async with sem:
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
                model_alias=model_alias,
            )
            latency_s = time.perf_counter() - t0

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
            if mode == "stub":
                corr = faith
            else:
                ov = _reference_overlap_score(a_resp.answer, str(tgt["reference_answer"]))
                corr = 1.0 if (faith > 0.0 and ov >= 0.35) else 0.0

        gen_models = [c.resolved_model for c in a_resp.usage.calls if c.operation == "generate"]
        return {
            "id": case["id"],
            "slice": slc,
            "question": str(inp["question"]),
            "expected_clause_ids": expected_ids,
            "cited_clause_ids": [c.clause_id for c in a_resp.citations],
            "refused": a_resp.refused,
            "answer_snippet": a_resp.answer[:200],
            "r5": r5,
            "mrr": mrr,
            "faith": faith,
            "corr": corr,
            "latency_s": latency_s,
            "cost_inr": float(a_resp.usage.cost_inr),
            "gen_model": gen_models[0] if gen_models else None,
            "public_sample": str(inp["tenant_id"]).startswith("tenant_") is False or slc != "tenant",
        }

    outcomes = await asyncio.gather(*(eval_one(c) for c in cases))

    recalls = [o["r5"] for o in outcomes]
    mrrs = [o["mrr"] for o in outcomes]
    faithfulness_scores = [o["faith"] for o in outcomes]
    correctness_scores = [o["corr"] for o in outcomes]
    latencies_s = [o["latency_s"] for o in outcomes]
    costs_inr = [o["cost_inr"] for o in outcomes]

    slice_buckets: dict[str, dict[str, list[float]]] = {}
    resolved_gen_model: str | None = None
    examples: list[dict[str, Any]] = []
    for o in outcomes:
        if resolved_gen_model is None and o["gen_model"]:
            resolved_gen_model = str(o["gen_model"])
        bucket = slice_buckets.setdefault(
            o["slice"],
            {"recall_at_5": [], "mrr_at_10": [], "faithfulness": [], "correctness": []},
        )
        bucket["recall_at_5"].append(o["r5"])
        bucket["mrr_at_10"].append(o["mrr"])
        bucket["faithfulness"].append(o["faith"])
        bucket["correctness"].append(o["corr"])
        if len(examples) < 6 and o["slice"] in {"standard", "as_of", "hindi", "abroad", "unanswerable"}:
            examples.append(
                {
                    "id": o["id"],
                    "slice": o["slice"],
                    "question": o["question"],
                    "cited": o["cited_clause_ids"],
                    "refused": o["refused"],
                    "answer": o["answer_snippet"],
                }
            )

    per_slice: dict[str, Any] = {}
    for slc, metrics in slice_buckets.items():
        r_ci = bootstrap_ci(metrics["recall_at_5"])
        f_ci = bootstrap_ci(metrics["faithfulness"])
        c_ci = bootstrap_ci(metrics["correctness"])
        per_slice[slc] = {
            "n": r_ci.n,
            "recall_at_5": {"mean": r_ci.mean, "ci_low": r_ci.ci_low, "ci_high": r_ci.ci_high},
            "faithfulness": {"mean": f_ci.mean, "ci_low": f_ci.ci_low, "ci_high": f_ci.ci_high},
            "answer_correctness": {"mean": c_ci.mean, "ci_low": c_ci.ci_low, "ci_high": c_ci.ci_high},
        }

    overall_r = bootstrap_ci(recalls)
    overall_mrr = bootstrap_ci(mrrs)
    overall_f = bootstrap_ci(faithfulness_scores)
    overall_c = bootstrap_ci(correctness_scores)
    mean_lat_ms = round((sum(latencies_s) / max(1, len(latencies_s))) * 1000.0, 2)
    return {
        "schema_version": "1.0.0",
        "suite": "answer",
        "split": split,
        "mode": mode,
        "snapshot_tag": snap_tag,
        "resolved_model": resolved_gen_model or service.router.aliases[model_alias].primary.model,
        "embed_model": embed_name,
        "reranker_model": Path(reranker_name).name
        if "/" in reranker_name or "\\" in reranker_name
        else reranker_name,
        "dataset_version": "citeright-golden-v2",
        "commit": git_commit_sha(short=True),
        "timestamp": datetime.now(UTC).isoformat(),
        "n": len(cases),
        "metrics": {
            "recall_at_5": asdict(overall_r),
            "mrr_at_10": asdict(overall_mrr),
            "faithfulness": asdict(overall_f),
            "answer_correctness": asdict(overall_c),
            "mean_cost_inr": round(sum(costs_inr) / max(1, len(costs_inr)), 6),
            "mean_latency_ms": mean_lat_ms,
        },
        "per_slice": per_slice,
        "sample_outputs": examples,
    }


async def run_ablation_ladder(
    *,
    split: str = "dev",
    mode: str = "stub",
    snapshot: str | None = None,
) -> dict[str, Any]:
    """Evaluate 7-arm retrieval ablation ladder keeping every negative/null delta row honestly."""
    cases = [c for c in _load_golden(split) if not c["targets"]["expected_refused"]]
    cfg = Settings()
    service, _alias, snap_tag, embed_name, reranker_name = _build_eval_service(
        cfg=cfg, mode=mode, snapshot=snapshot
    )

    from citeright.api.schemas import SearchRequest

    # (arm_name, search_mode, use_rerank, lexical_scoring, contextual)
    arms = (
        ("lexical_ts_rank_cd", "lexical", False, "ts_rank_cd", False),
        ("lexical_pg_textsearch", "lexical", False, "bm25", False),
        ("dense", "dense", False, None, False),
        ("hybrid_rrf", "hybrid", False, "bm25", False),
        ("hybrid_rerank", "hybrid", True, "bm25", False),
        ("hybrid_rerank_contextual", "hybrid", True, "bm25", True),
        ("long_context_baseline", "dense", False, None, False),
    )

    arm_scores: dict[str, list[float]] = {}
    for arm_name, search_mode, use_rerank, lex_scoring, ctx_mode in arms:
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
            # Negative control: long_context_baseline omits idref, applies_to, and asOf tightening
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
                lexical_scoring=lex_scoring,
                contextual=ctx_mode,
            )
            r5, _ = _recall_and_mrr([r.clause_id for r in resp.results], list(tgt["expected_clause_ids"]), k=5)
            per_case.append(r5)
        arm_scores[arm_name] = per_case

    baseline_arm = arm_scores["hybrid_rrf"]
    rows: list[dict[str, Any]] = []
    for arm_name, *_ in arms:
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

    rerank_short = Path(reranker_name).name if "/" in reranker_name or "\\" in reranker_name else reranker_name
    return {
        "schema_version": "1.0.0",
        "suite": "ablation",
        "split": split,
        "mode": mode,
        "snapshot_tag": snap_tag,
        "embed_model": embed_name,
        "reranker_model": rerank_short,
        "hardware_or_model": f"{embed_name} + {rerank_short}",
        "dataset_version": "citeright-golden-v2",
        "commit": git_commit_sha(short=True),
        "timestamp": datetime.now(UTC).isoformat(),
        "arms": rows,
    }


async def run_indiafinbench_eval(*, split: str = "test", mode: str = "stub") -> dict[str, Any]:
    """Run Inspect AI evaluation task on cached CC-BY-4.0 IndiaFinBench splits or offline fallback."""
    from citeright.eval.indiafinbench import evaluate_indiafinbench

    target_split = split if split in {"dev", "test", "all"} else "test"
    return await evaluate_indiafinbench(split=target_split, mode=mode, allow_network=(mode != "stub"))


def _save_result(suite: str, payload: dict[str, Any]) -> Path:
    day = datetime.now(UTC).date().isoformat()
    out_dir = REPO_ROOT / "results" / suite / f"{day}-{payload['commit']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def run_eval_cli(
    *,
    suite: str = "answer",
    split: str = "dev",
    mode: str = "stub",
    snapshot: str | None = None,
) -> int:
    """CLI entrypoint for `make eval SUITE=...`."""
    if suite == "probes":
        res = asyncio.run(run_probe_suite(min_total=1050, mode=mode))
        out = save_probe_results(res)
        print(f"[eval:probes] n={res['n']} leaks={res['leaks']} passed={res['passed']} -> {out}")
        return 0 if res["passed"] else 1
    if suite == "ablation":
        res = asyncio.run(run_ablation_ladder(split=split, mode=mode, snapshot=snapshot))
        out = _save_result("ablation", res)
        print(f"[eval:ablation] mode={mode} snapshot={res['snapshot_tag']} arms={len(res['arms'])} -> {out}")
        return 0
    if suite == "indiafinbench":
        res = asyncio.run(run_indiafinbench_eval(split=split, mode=mode))
        out = _save_result("indiafinbench", res)
        print(
            f"[eval:indiafinbench] split={res.get('split', split)} mode={res['mode']} "
            f"n={res['n']} recall@5={res.get('recall_at_5', {}).get('mean')} "
            f"accuracy={res.get('accuracy', {}).get('mean')} -> {out}"
        )
        return 0
    res = asyncio.run(run_answer_eval(split=split, mode=mode, snapshot=snapshot))
    out = _save_result("answer", res)
    print(
        f"[eval:answer] split={split} mode={mode} snapshot={res['snapshot_tag']} n={res['n']} "
        f"recall@5={res['metrics']['recall_at_5']['mean']} "
        f"faithfulness={res['metrics']['faithfulness']['mean']} -> {out}"
    )
    return 0
