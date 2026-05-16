.PHONY: setup check test demo data migrate seed clean

setup:
	uv sync --all-groups --extra ingest

check:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts
	uv run pyrefly check
	uv run python scripts/check_hygiene.py
	uv run pytest tests/unit tests/contract -v

test:
	uv run pytest tests/unit tests/contract tests/api tests/mcp -v

test-db:
	uv run pytest tests/db -v -m db

migrate:
	uv run python -m citeright.cli migrate

seed:
	uv run python -m citeright.cli seed

data:
	uv run python -m citeright.cli data

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
