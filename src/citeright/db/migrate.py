"""PostgreSQL 17+/18 plain-SQL migration runner using psycopg 3.3 async."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import LiteralString, cast

import psycopg

from citeright.config import Settings

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


async def apply_migrations(database_admin_url: str) -> list[str]:
    """Apply all SQL migrations idempotently in lexical filename order."""
    applied: list[str] = []
    files = sorted(MIGRATIONS_DIR.glob("*.sql"))
    async with await psycopg.AsyncConnection.connect(database_admin_url, autocommit=True) as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                filename TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            );
            """
        )
        rows = await (await conn.execute("SELECT filename FROM schema_migrations")).fetchall()
        already = {str(r[0]) for r in rows}

        for sql_file in files:
            if sql_file.name in already:
                continue
            sql_text = sql_file.read_text(encoding="utf-8")
            await conn.execute(cast(LiteralString, sql_text))
            await conn.execute(
                "INSERT INTO schema_migrations (filename) VALUES (%s)",
                (sql_file.name,),
            )
            applied.append(sql_file.name)
    return applied


def run_migrations_sync(database_admin_url: str | None = None) -> list[str]:
    """Synchronous entrypoint for CLI and Makefile migrate target."""
    url = database_admin_url or Settings().database_admin_url
    return asyncio.run(apply_migrations(url))
