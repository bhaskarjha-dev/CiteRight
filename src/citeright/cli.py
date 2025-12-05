"""CLI entrypoint for CiteRight ingestion, migration, and HTTP/SSE serving."""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="citeright", description="CiteRight regulatory RAG CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("migrate", help="Apply PostgreSQL schema and FORCE RLS migrations")
    seed_p = sub.add_parser("seed", help="Seed a C1 snapshot into PostgreSQL")
    seed_p.add_argument("--manifest", default="contracts/c1/fixtures/corpus-fixture-v2/manifest.json")
    data_p = sub.add_parser("data", help="Run polite incremental ingestion and build C1 snapshot")
    data_p.add_argument("--sources", default="configs/sources.yaml")
    data_p.add_argument("--snapshot-tag", default=None)
    data_p.add_argument("--offline-fixtures", action="store_true")
    serve_p = sub.add_parser("serve", help="Run FastAPI HTTP + SSE MCP server")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "migrate":
        from citeright.db.migrate import run_migrations_sync

        run_migrations_sync()
        return 0
    if args.command == "seed":
        from citeright.ingest.loader import seed_manifest_sync

        seed_manifest_sync(args.manifest)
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
    return 1


if __name__ == "__main__":
    sys.exit(main())
