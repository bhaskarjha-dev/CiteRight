"""Repository hygiene guard checking private-file exclusions and artifact limits."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

MAX_TRACKED_BYTES = 200 * 1024
FORBIDDEN_PATHS = (".spec/", "CONTRACT.md", ".env")
ALLOWED_LARGE_EXTENSIONS = {".json", ".jsonl", ".md", ".lock"}
ALLOWED_LARGE_NAMES = {"uv.lock"}


def get_tracked_or_unignored_files(root: Path) -> list[Path]:
    """List git-tracked and untracked non-ignored files."""
    git_exe = shutil.which("git") or "git"
    proc = subprocess.run(
        [git_exe, "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    return [root / line.strip() for line in proc.stdout.splitlines() if line.strip()]


def check_hygiene(root: Path) -> list[str]:
    """Validate exclusion rules, file sizes, and binary artifact constraints."""
    errors: list[str] = []
    files = get_tracked_or_unignored_files(root)

    for path in files:
        rel = path.relative_to(root).as_posix()
        for prefix in FORBIDDEN_PATHS:
            if rel == ".env.example":
                continue
            if rel == prefix or rel.startswith(prefix):
                errors.append(f"Forbidden path exposed to git: {rel}")

        if not path.is_file():
            continue

        size = path.stat().st_size
        if (
            size > MAX_TRACKED_BYTES
            and path.suffix.lower() not in ALLOWED_LARGE_EXTENSIONS
            and path.name not in ALLOWED_LARGE_NAMES
        ):
            errors.append(f"Oversized non-text/binary file ({size} bytes > {MAX_TRACKED_BYTES}): {rel}")
        if path.suffix.lower() in {
            ".pdf",
            ".sqlite",
            ".sqlite3",
            ".db",
            ".eval",
            ".onnx",
            ".bin",
        } and not rel.startswith("tests/fixtures/"):
            errors.append(f"Artifact extension must stay outside git: {rel}")

    return errors
