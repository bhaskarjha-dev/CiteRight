.PHONY: setup check test demo data eval bench cost evidence gate migrate seed clean

SUITE ?= answer
SPLIT ?= dev
MODE ?= stub
CLOUD ?= 0
CONCURRENCY ?= 1,4,8

setup:
	uv sync --all-groups --extra ingest --extra eval

check:
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts
	uv run pyrefly check
	uv lock --check
	uv run python scripts/check_hygiene.py
	uv run pytest tests/unit tests/contract -v
	uv run python -m citeright.cli eval --suite probes --mode stub
	uv run python -m citeright.cli gate

test:
	uv run pytest tests/unit tests/contract tests/api tests/mcp -v

test-db:
	uv run pytest tests/db -v -m db

demo:
	uv run python -m citeright.cli demo

migrate:
	uv run python -m citeright.cli migrate

seed:
	uv run python -m citeright.cli seed

data:
	uv run python -m citeright.cli data

eval:
	uv run python -m citeright.cli eval --suite $(SUITE) --split $(SPLIT) --mode $(MODE)

bench:
	@if [ "$(CLOUD)" = "1" ]; then bash scripts/cloud_bench.sh; else uv run python -m citeright.cli bench --concurrency $(CONCURRENCY); fi

cost:
	uv run python -m citeright.cli cost

evidence:
	uv run python -m citeright.cli evidence

gate:
	uv run python -m citeright.cli gate

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
