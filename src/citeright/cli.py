"""Unified CLI entrypoint backing all Makefile targets."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    """Build top-level CLI parser for CiteRight."""
    parser = argparse.ArgumentParser(
        prog="citeright",
        description="CiteRight regulatory RAG ingestion, serving, evaluation, and evidence CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("migrate", help="Apply PostgreSQL schema and FORCE RLS migrations")

    seed_p = sub.add_parser("seed", help="Seed a C1 snapshot and 5 synthetic firms into PostgreSQL")
    seed_p.add_argument(
        "--manifest",
        default="contracts/c1/fixtures/corpus-fixture-v2/manifest.json",
    )
    seed_p.add_argument(
        "--embed",
        action="store_true",
        help="Compute missing local ONNX embeddings and append to cache while seeding.",
    )

    data_p = sub.add_parser("data", help="Run polite incremental ingestion and build C1 snapshot")
    data_p.add_argument("--sources", default="configs/sources.yaml")
    data_p.add_argument("--snapshot-tag", default=None)
    data_p.add_argument("--offline-fixtures", action="store_true")

    serve_p = sub.add_parser("serve", help="Run FastAPI HTTP/SSE + stateless /mcp server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    eval_p = sub.add_parser("eval", help="Run evaluation suites (golden, ablation, probes, indiafinbench)")
    eval_p.add_argument("--suite", default="answer")
    eval_p.add_argument("--split", default="dev")
    eval_p.add_argument("--mode", default="stub", choices=["stub", "live", "local_gpu", "neural"])
    eval_p.add_argument("--snapshot", default=None, help="Optional snapshot directory name under data/snapshots/")

    bench_p = sub.add_parser("bench", help="Run async HTTP concurrency load benchmark")
    bench_p.add_argument("--concurrency", default="1,4,8")
    bench_p.add_argument("--cloud", action="store_true")
    bench_p.add_argument("--mode", default="stub", choices=["stub", "live", "local_gpu"])
    bench_p.add_argument("--url", default=None)
    bench_p.add_argument("--token", default=None)
    bench_p.add_argument("--billed-inr", type=float, default=None)

    sub.add_parser("cost", help="Compute unit economics from results/ and configs/prices.yaml")
    sub.add_parser("evidence", help="Compile evidence.json and update README/doc tables")
    sub.add_parser("gate", help="Enforce holdout.toml quality, latency, cost, and isolation gates")
    sub.add_parser("demo", help="Run offline deterministic end-to-end demo (< 5 min)")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute CLI command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    # Commands are dispatched cleanly as subsystems are wired in Stages 1-4.
    if args.command == "demo":
        from citeright.demo import run_demo

        return run_demo()
    if args.command == "migrate":
        from citeright.db.migrate import run_migrations_sync

        run_migrations_sync()
        return 0
    if args.command == "seed":
        from citeright.ingest.loader import seed_manifest_sync

        seed_manifest_sync(args.manifest, embed_missing=args.embed)
        return 0
    if args.command == "data":
        from citeright.ingest.pipeline import run_ingestion_sync

        return run_ingestion_sync(
            sources_path=args.sources,
            snapshot_tag=args.snapshot_tag,
            offline_fixtures=args.offline_fixtures,
        )
    if args.command == "serve":
        import uvicorn

        uvicorn.run("citeright.api.app:create_app", factory=True, host=args.host, port=args.port)
        return 0
    if args.command == "eval":
        from citeright.eval.runner import run_eval_cli

        return run_eval_cli(suite=args.suite, split=args.split, mode=args.mode, snapshot=args.snapshot)
    if args.command == "bench":
        from citeright.bench.runner import run_bench_cli

        return run_bench_cli(
            concurrency_spec=args.concurrency,
            cloud=args.cloud,
            mode=args.mode,
            url=args.url,
            token=args.token,
            billed_inr=args.billed_inr,
        )
    if args.command == "cost":
        from citeright.eval.cost import run_cost_cli

        return run_cost_cli()
    if args.command == "evidence":
        from citeright.evidence import run_evidence_cli

        return run_evidence_cli()
    if args.command == "gate":
        from citeright.eval.gate import run_gate_cli

        return run_gate_cli()
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
