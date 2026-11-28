"""Deterministic unit-economics calculator reading results/ and configs/prices.yaml."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from citeright.config import REPO_ROOT, git_commit_sha, load_price_table


def compute_cost_report() -> dict[str, Any]:
    """Compute per-model-alias INR/answer unit economics at standard RAG token budgets."""
    prices = load_price_table()
    # Standard RAG budget observed across retrieval-grounded prompts:
    # ~1,800 input tokens (with 900 cached prefix tokens) + ~180 output tokens + ~40 query embed tokens
    sample_in = 1800
    sample_cached = 900
    sample_out = 180
    embed_in = 40
    embed_usd, embed_inr = prices.compute_cost("gemini-embedding-2", embed_in, 0, 0)

    comparison: list[dict[str, Any]] = []
    for model_name, entry in prices.models.items():
        if model_name in {
            "gemini-embedding-2",
            "bge-reranker-v2-m3-local",
            "qwen3-embedding-0.6b-local",
            "multilingual-e5-base-onnx",
        }:
            continue
        gen_usd, gen_inr = prices.compute_cost(model_name, sample_in, sample_cached, sample_out)
        total_inr = round(embed_inr + gen_inr, 6)
        comparison.append(
            {
                "model": model_name,
                "provider": entry.provider,
                "free_tier": entry.free_tier_available,
                "total_usd_per_answer": round(embed_usd + gen_usd, 8),
                "total_inr_per_answer": total_inr,
                "within_inr_0_50_budget": total_inr <= 0.50,
            }
        )

    comparison.sort(key=lambda item: float(item["total_inr_per_answer"]))
    sha = git_commit_sha(short=True)
    return {
        "schema_version": "1.0.0",
        "price_table_date": prices.effective_date,
        "usd_to_inr": prices.usd_to_inr,
        "assumptions": {
            "query_embed_tokens": embed_in,
            "generation_input_tokens": sample_in,
            "generation_cached_tokens": sample_cached,
            "generation_output_tokens": sample_out,
        },
        "default_model": "gemini-3.5-flash-lite",
        "default_inr_per_answer": next(
            c["total_inr_per_answer"] for c in comparison if c["model"] == "gemini-3.5-flash-lite"
        ),
        "comparison": comparison,
        "timestamp": datetime.now(UTC).isoformat(),
        "commit": sha,
    }


def run_cost_cli() -> int:
    """CLI entrypoint for `make cost`."""
    report = compute_cost_report()
    day = datetime.now(UTC).date().isoformat()
    out_dir = REPO_ROOT / "results/cost" / f"{day}-{report['commit']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[cost] Default gemini-3.5-flash-lite = INR {report['default_inr_per_answer']:.4f}/answer "
        f"(budget <= 0.50). Report: {out_path}"
    )
    return 0
