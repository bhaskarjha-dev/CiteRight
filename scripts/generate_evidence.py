"""Standalone script wrapper invoking `citeright.evidence.run_evidence_cli`."""

from __future__ import annotations

import sys

from citeright.evidence import run_evidence_cli

if __name__ == "__main__":
    sys.exit(run_evidence_cli())
