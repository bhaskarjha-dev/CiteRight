"""Repository hygiene guard CLI for CI and pre-commit hooks."""

from __future__ import annotations

import sys
from pathlib import Path

from citeright.hygiene import check_hygiene


def main() -> int:
    """CLI entrypoint for hygiene validation."""
    root = Path(__file__).resolve().parent.parent
    errors = check_hygiene(root)
    if errors:
        for err in errors:
            print(f"[hygiene] ERROR: {err}", file=sys.stderr)
        return 1
    print("[hygiene] OK: exclusions, size limits, and artifact guards clean.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
