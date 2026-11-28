"""Tests for evaluation runners, async benchmark/billing delta, release gate, CLI, and demo."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest
import respx

from citeright.bench.runner import reconcile_billing_delta, run_async_load_sweep, run_bench_cli
from citeright.cli import build_parser
from citeright.cli import main as cli_main
from citeright.config import REPO_ROOT
from citeright.demo import _run_demo_async
from citeright.eval.gate import evaluate_release_gates
from citeright.eval.indiafinbench import evaluate_indiafinbench
from citeright.eval.probes import run_probe_suite
from citeright.eval.runner import run_ablation_ladder, run_answer_eval
from citeright.evidence import compile_evidence, run_evidence_cli


@pytest.mark.anyio
async def test_eval_runners_and_indiafinbench_branches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ans = await run_answer_eval(split="dev", mode="stub")
    assert ans["n"] >= 100
    assert ans["metrics"]["recall_at_5"]["mean"] >= 0.85

    ab = await run_ablation_ladder(split="dev", mode="stub")
    assert len(ab["arms"]) == 7
    assert any(arm["delta_vs_hybrid_rrf"] < 0.0 for arm in ab["arms"])

    monkeypatch.setattr("citeright.eval.indiafinbench.INDIAFINBENCH_MANIFEST", tmp_path / "ifb_manifest.json")
    ifb_cached = await evaluate_indiafinbench(split="dev", mode="stub")
    assert ifb_cached["n"] >= 3
    assert ifb_cached["recall_at_5"]["mean"] > 0.5

    # Verify offline fixture fallback when IndiaFinBench cache dir is empty.
    monkeypatch.setattr("citeright.eval.indiafinbench.INDIAFINBENCH_CACHE_DIR", tmp_path / "empty_ifb")
    ifb_fallback = await evaluate_indiafinbench(split="dev", mode="stub", allow_network=False)
    assert ifb_fallback["source_mode"] == "fixture_smoke"
    assert ifb_fallback["n"] == 3

    probe_small = await run_probe_suite(min_total=14, mode="stub")
    assert probe_small["n"] == 14
    assert probe_small["leaks"] == 0
    assert probe_small["passed"] is False  # n < 1000 minimum threshold


@pytest.mark.anyio
async def test_bench_billing_reconciliation_gate_and_demo(tmp_path: Path) -> None:
    ok_bill = reconcile_billing_delta(model_estimated_inr=10.0, billed_gross_inr=11.0, max_delta_pct=15.0)
    assert ok_bill["within_budget"] is True
    assert ok_bill["delta_pct"] <= 15.0

    bad_bill = reconcile_billing_delta(model_estimated_inr=10.0, billed_gross_inr=15.0, max_delta_pct=15.0)
    assert bad_bill["within_budget"] is False

    with pytest.raises(ValueError):
        run_bench_cli(cloud=True)

    # Run a lightweight async sweep over the live ASGI app
    from citeright.api.app import create_app
    from citeright.auth.oauth import OAuth21Verifier
    from citeright.config import Settings
    from citeright.testing_oidc import EphemeralOIDCIssuer

    issuer = EphemeralOIDCIssuer()
    app = create_app(
        settings=Settings(
            oauth_issuer=issuer.issuer,
            oauth_audience=issuer.audience,
            oauth_protected_resource_url=issuer.audience,
        ),
        verifier=OAuth21Verifier(
            expected_issuer=issuer.issuer,
            expected_audience=issuer.audience,
            jwks=issuer.jwks(),
        ),
        offline_mode=True,
    )
    tok = issuer.issue_token(sub="u", tenant_id="tenant_a", acl_groups=["tenant_a:compliance"])
    async with app.router.lifespan_context(app):
        sweep = await run_async_load_sweep(
            app_or_url=app,
            headers={"Authorization": f"Bearer {tok}"},
            questions=["Under clause 18.b what is the V-CIP retention requirement?"],
            concurrency_levels=(1, 2),
            warmup_requests=1,
        )
    assert sweep["overall"]["errors"] == 0
    assert sweep["overall"]["p95_s"] <= 2.5

    # Verify CLI parser handles new gate and cloud bench arguments
    parser = build_parser()
    assert parser.parse_args(["gate"]).command == "gate"
    b_args = parser.parse_args(["bench", "--cloud", "--url", "https://svc.run.app", "--billed-inr", "4.5"])
    assert b_args.cloud is True and b_args.billed_inr == 4.5

    # Verify release gate passes on repo and fails on tampered frozen splits.sha256 copy
    gate_ok = evaluate_release_gates(REPO_ROOT)
    assert gate_ok["passed"] is True

    fake_repo = tmp_path / "repo"
    for folder in ("eval/golden", "results", "contracts/c8", "docs"):
        shutil.copytree(REPO_ROOT / folder, fake_repo / folder)
    shutil.copy2(REPO_ROOT / "holdout.toml", fake_repo / "holdout.toml")
    shutil.copy2(REPO_ROOT / "evidence.json", fake_repo / "evidence.json")
    (fake_repo / "eval/golden/splits.sha256").write_text("0" * 64 + "  dev.jsonl\n", encoding="utf-8")
    gate_fail = evaluate_release_gates(fake_repo)
    assert gate_fail["passed"] is False
    assert any("frozen_splits_sha256" in f for f in gate_fail["failures"])

    # Verify C8 compiler and end-to-end demo coroutine
    ev = compile_evidence()
    assert len(ev["rows"]) == 9
    assert json.loads(json.dumps(ev))["project"] == "CiteRight"
    assert await _run_demo_async() == 0


def test_cloud_bench_evidence_cli_and_gate_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_root = tmp_path / "citeright"
    for folder in ("results", "contracts/c8"):
        shutil.copytree(REPO_ROOT / folder, fake_root / folder)
    shutil.rmtree(fake_root / "results/bench", ignore_errors=True)
    (fake_root / "docs").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "README.md", fake_root / "README.md")
    shutil.copy2(REPO_ROOT / "holdout.toml", fake_root / "holdout.toml")

    monkeypatch.setattr("citeright.bench.runner.REPO_ROOT", fake_root)
    with respx.mock(assert_all_called=True) as mock:
        mock.post("https://citeright-cloud.run.app/v1/answer").mock(
            return_value=httpx.Response(200, json={"usage": {"cost_inr": 0.05}})
        )
        rc_bench = run_bench_cli(
            concurrency_spec="1",
            cloud=True,
            url="https://citeright-cloud.run.app",
            token="iap-token",
            billed_inr=0.20,
        )
    assert rc_bench == 0
    cloud_res = json.loads(next(fake_root.glob("results/bench/*/results.json")).read_text(encoding="utf-8"))
    assert cloud_res["mode"] == "cloud_run"
    assert cloud_res["billing_reconciliation"]["within_budget"] is True

    monkeypatch.setattr("citeright.evidence.REPO_ROOT", fake_root)
    monkeypatch.setenv("CITERIGHT_CI_RUN_URL", "https://github.com/bhaskarjha-dev/CiteRight/actions/runs/1")
    assert run_evidence_cli() == 0
    assert json.loads((fake_root / "evidence.json").read_text(encoding="utf-8"))["ci_run_url"].endswith("/runs/1")
    assert (fake_root / "evidence.json").exists()
    assert (fake_root / "docs/ablation-log.md").exists()
    assert (fake_root / "docs/tradeoffs.md").exists()

    assert cli_main(["gate"]) == 0
