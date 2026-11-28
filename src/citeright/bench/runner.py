"""Built-in async HTTP/SSE concurrency benchmark runner (zero Locust)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from typing import Any

import httpx
import numpy as np

from citeright.config import REPO_ROOT, Settings, git_commit_sha


async def run_async_load_sweep(
    *,
    app_or_url: Any,
    headers: dict[str, str],
    questions: list[str],
    concurrency_levels: tuple[int, ...] = (1, 4, 8),
    warmup_requests: int = 3,
    is_asgi: bool = True,
) -> dict[str, Any]:
    """Run async concurrency sweep (1, 4, 8) collecting p50/p95/p99 latency and cost metrics."""
    transport = httpx.ASGITransport(app=app_or_url) if is_asgi else None
    base_url = "http://citeright.test" if is_asgi else str(app_or_url).rstrip("/")

    async with httpx.AsyncClient(transport=transport, base_url=base_url, timeout=30.0) as client:
        for i in range(warmup_requests):
            q = questions[i % len(questions)]
            await client.post("/v1/answer", headers=headers, json={"question": q})

        levels: list[dict[str, Any]] = []
        all_latencies: list[float] = []
        all_costs_inr: list[float] = []
        all_errors = 0

        for conc in concurrency_levels:
            sem = asyncio.Semaphore(conc)
            latencies_s: list[float] = []
            costs_inr: list[float] = []
            errors = 0

            async def one_call(
                idx: int,
                *,
                _sem: asyncio.Semaphore = sem,
                _lat: list[float] = latencies_s,
                _costs: list[float] = costs_inr,
            ) -> None:
                nonlocal errors
                q = questions[idx % len(questions)]
                async with _sem:
                    t0 = time.perf_counter()
                    resp = await client.post("/v1/answer", headers=headers, json={"question": q})
                    dt = time.perf_counter() - t0
                    _lat.append(dt)
                    if resp.status_code != 200:
                        errors += 1
                        return
                    payload = resp.json()
                    _costs.append(float(payload.get("usage", {}).get("cost_inr", 0.0)))

            total_reqs = max(conc * 4, len(questions))
            t_sweep0 = time.perf_counter()
            await asyncio.gather(*(one_call(i) for i in range(total_reqs)))
            sweep_dur = max(1e-6, time.perf_counter() - t_sweep0)

            arr = np.array(latencies_s, dtype=float)
            levels.append(
                {
                    "concurrency": conc,
                    "requests": total_reqs,
                    "errors": errors,
                    "rps": round(total_reqs / sweep_dur, 2),
                    "p50_s": round(float(np.percentile(arr, 50)), 4),
                    "p95_s": round(float(np.percentile(arr, 95)), 4),
                    "p99_s": round(float(np.percentile(arr, 99)), 4),
                    "mean_cost_inr": round(float(np.mean(costs_inr)) if costs_inr else 0.0, 6),
                }
            )
            all_latencies.extend(latencies_s)
            all_costs_inr.extend(costs_inr)
            all_errors += errors

    all_arr = np.array(all_latencies, dtype=float)
    return {
        "schema_version": "1.0.0",
        "timestamp": datetime.now(UTC).isoformat(),
        "commit": git_commit_sha(short=True),
        "overall": {
            "requests": len(all_latencies),
            "errors": all_errors,
            "p50_s": round(float(np.percentile(all_arr, 50)), 4),
            "p95_s": round(float(np.percentile(all_arr, 95)), 4),
            "p99_s": round(float(np.percentile(all_arr, 99)), 4),
            "mean_cost_inr": round(float(np.mean(all_costs_inr)) if all_costs_inr else 0.0, 6),
        },
        "levels": levels,
    }


def reconcile_billing_delta(
    model_estimated_inr: float,
    billed_gross_inr: float,
    *,
    max_delta_pct: float = 15.0,
) -> dict[str, Any]:
    """Verify modeled INR cost vs billed Cloud Run/SQL/API gross spend stays within budget."""
    denom = max(billed_gross_inr, model_estimated_inr, 1e-9)
    delta_pct = round(abs(billed_gross_inr - model_estimated_inr) / denom * 100.0, 2)
    return {
        "model_estimated_inr": round(model_estimated_inr, 6),
        "billed_gross_inr": round(billed_gross_inr, 6),
        "delta_pct": delta_pct,
        "max_delta_pct": max_delta_pct,
        "within_budget": delta_pct <= max_delta_pct,
    }


def run_bench_cli(
    *,
    concurrency_spec: str = "1,4,8",
    cloud: bool = False,
    mode: str = "stub",
    url: str | None = None,
    token: str | None = None,
    billed_inr: float | None = None,
) -> int:
    """CLI entrypoint for `make bench` (offline ASGI, local_gpu ASGI, or live Cloud Run IAP sweep)."""
    from citeright.api.app import create_app
    from citeright.auth.oauth import OAuth21Verifier
    from citeright.testing_oidc import EphemeralOIDCIssuer

    levels = tuple(int(x.strip()) for x in concurrency_spec.split(",") if x.strip())
    questions = [
        "What is the periodic re-KYC update frequency for high risk customers under RBI/2025-26/100?",
        "What are the V-CIP recording archival requirements under clause 18.b?",
        "What is the digital lending cooling-off period under DOR.RRC.REC.302/33-01-010/2025-26?",
        "Within how many hours must cyber security incidents be reported to RBI?",
    ]

    if cloud:
        target_url = (url or os.environ.get("CITERIGHT_SERVICE_URL", "")).strip()
        bearer = (token or os.environ.get("CITERIGHT_BEARER_TOKEN", "")).strip()
        if not target_url or not bearer:
            raise ValueError(
                "Cloud benchmark requires --url/CITERIGHT_SERVICE_URL and --token/CITERIGHT_BEARER_TOKEN."
            )
        summary = asyncio.run(
            run_async_load_sweep(
                app_or_url=target_url,
                headers={"Authorization": f"Bearer {bearer}"},
                questions=questions,
                concurrency_levels=levels,
                is_asgi=False,
            )
        )
        summary["mode"] = "cloud_run"
        billed_val = billed_inr
        if billed_val is None and os.environ.get("CITERIGHT_BILLED_INR"):
            billed_val = float(os.environ["CITERIGHT_BILLED_INR"])
        if billed_val is not None:
            est_total = float(summary["overall"]["mean_cost_inr"]) * int(summary["overall"]["requests"])
            summary["billing_reconciliation"] = reconcile_billing_delta(est_total, billed_val)
    else:
        issuer = EphemeralOIDCIssuer()
        is_local_gpu = mode == "local_gpu"
        app_store = None
        app_router = None
        resolved_snapshot_tag = Settings().snapshot_tag
        if is_local_gpu:
            from citeright.eval.runner import _resolve_snapshot_dir
            from citeright.ingest.fixtures import load_inmemory_fixture_store, load_inmemory_snapshot_store
            from citeright.llm import ModelRouter

            snap_dir = _resolve_snapshot_dir(None)
            app_store = (
                load_inmemory_snapshot_store(snap_dir, use_local_embed=True)
                if snap_dir is not None
                else load_inmemory_fixture_store(resolved_snapshot_tag, use_local_embed=True)
            )
            resolved_snapshot_tag = app_store._snapshot_tag
            app_router = ModelRouter(offline_mode=False, use_local_embed=True)

        cfg = Settings(
            snapshot_tag=resolved_snapshot_tag,
            oauth_issuer=issuer.issuer,
            oauth_audience=issuer.audience,
            oauth_protected_resource_url=issuer.audience,
            rerank_backend="onnx" if is_local_gpu else "lexical",
            default_model_alias="local-gpu" if is_local_gpu else "chat-default",
        )
        verifier = OAuth21Verifier(
            expected_issuer=issuer.issuer,
            expected_audience=issuer.audience,
            jwks=issuer.jwks(),
        )

        app = create_app(
            settings=cfg,
            store=app_store,
            router=app_router,
            verifier=verifier,
            offline_mode=not is_local_gpu,
        )
        tok = issuer.issue_token(
            sub="bench-user-a",
            tenant_id="tenant_a",
            acl_groups=["tenant_a:compliance", "tenant_a:risk"],
        )

        async def _run_local() -> dict[str, Any]:
            async with app.router.lifespan_context(app):
                return await run_async_load_sweep(
                    app_or_url=app,
                    headers={"Authorization": f"Bearer {tok}"},
                    questions=questions,
                    concurrency_levels=levels,
                    is_asgi=True,
                )

        summary = asyncio.run(_run_local())
        summary["mode"] = "local_gpu_asgi" if is_local_gpu else "offline_asgi_fixture"

    day_dir = REPO_ROOT / "results/bench" / f"{datetime.now(UTC).date().isoformat()}-{git_commit_sha(short=True)}"
    day_dir.mkdir(parents=True, exist_ok=True)
    out = day_dir / "results.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _digest = hashlib.sha256(out.read_bytes()).hexdigest()[:12]
    print(f"[bench] Wrote {out} (sha256={_digest}) mode={summary['mode']} p95={summary['overall']['p95_s']}s")
    return 0
