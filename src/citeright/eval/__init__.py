"""Evaluation harnesses, statistical CIs, >=1,000 cross-tenant probes, and unit economics."""

from citeright.eval.stats import bootstrap_ci, cohens_kappa_with_ci, paired_bootstrap_delta, wilson_interval

__all__ = [
    "bootstrap_ci",
    "cohens_kappa_with_ci",
    "paired_bootstrap_delta",
    "wilson_interval",
]
