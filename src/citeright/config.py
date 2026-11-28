"""Configuration loaders for CiteRight runtime, model routing, and unit-cost tables."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() or (parent / "configs/models.yaml").exists():
            return parent
    return Path.cwd()


REPO_ROOT = _find_repo_root()


def git_commit_sha(*, short: bool = False) -> str:
    """Return current git commit SHA or fallback when running outside a git commit."""
    git_exe = shutil.which("git") or "git"
    args = [git_exe, "rev-parse", "--short", "HEAD"] if short else [git_exe, "rev-parse", "HEAD"]
    try:
        proc = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
        sha = proc.stdout.strip()
        return sha or ("uncommitted" if short else "0" * 40)
    except Exception:
        return "uncommitted" if short else "0" * 40


@dataclass(frozen=True, slots=True)
class ModelEndpointConfig:
    """Single provider endpoint backing a logical model alias."""

    provider: str
    model: str
    api_mode: str = "interactions"
    base_url: str | None = None
    dimensions: int | None = None
    rpm_limit: int = 30
    tpm_limit: int = 250000
    timeout_s: float = 20.0


@dataclass(frozen=True, slots=True)
class AliasConfig:
    """Primary endpoint plus ordered fallback chain for a logical alias."""

    name: str
    primary: ModelEndpointConfig
    fallbacks: tuple[ModelEndpointConfig, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """List price entry in USD per 1M tokens from configs/prices.yaml."""

    model: str
    provider: str
    input_per_1m_usd: float
    cached_input_per_1m_usd: float
    output_per_1m_usd: float
    free_tier_available: bool
    source: str


@dataclass(frozen=True, slots=True)
class PriceTable:
    """Dated list-price table converting token counts into USD and INR."""

    effective_date: str
    usd_to_inr: float
    models: dict[str, ModelPrice] = field(default_factory=dict)

    def compute_cost(
        self,
        model: str,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
    ) -> tuple[float, float]:
        """Compute deterministic (cost_usd, cost_inr) for a model invocation."""
        entry = self.models.get(model)
        if entry is None:
            return (0.0, 0.0)
        uncached_input = max(0, input_tokens - cached_tokens)
        usd = (
            (uncached_input / 1_000_000.0) * entry.input_per_1m_usd
            + (cached_tokens / 1_000_000.0) * entry.cached_input_per_1m_usd
            + (output_tokens / 1_000_000.0) * entry.output_per_1m_usd
        )
        inr = usd * self.usd_to_inr
        return (round(usd, 8), round(inr, 6))


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime settings read from environment variables with safe local defaults."""

    database_url: str = field(
        default_factory=lambda: os.environ.get(
            "DATABASE_URL",
            "postgresql://citeright_app:citeright_app@localhost:5432/citeright",
        )
    )
    database_admin_url: str = field(
        default_factory=lambda: os.environ.get(
            "DATABASE_ADMIN_URL",
            os.environ.get(
                "DATABASE_URL",
                "postgresql://postgres:postgres@localhost:5432/citeright",
            ),
        )
    )
    snapshot_tag: str = field(
        default_factory=lambda: os.environ.get("CITERIGHT_SNAPSHOT_TAG", "corpus-fixture-v2")
    )
    auth_mode: str = field(default_factory=lambda: os.environ.get("CITERIGHT_AUTH_MODE", "oidc"))
    oauth_issuer: str = field(
        default_factory=lambda: os.environ.get("OAUTH_ISSUER", "https://auth.citeright.local")
    )
    oauth_audience: str = field(
        default_factory=lambda: os.environ.get("OAUTH_AUDIENCE", "https://api.citeright.local/mcp")
    )
    oauth_jwks_url: str | None = field(default_factory=lambda: os.environ.get("OAUTH_JWKS_URL"))
    oauth_protected_resource_url: str = field(
        default_factory=lambda: os.environ.get("OAUTH_PROTECTED_RESOURCE_URL", "http://localhost:8000/mcp")
    )
    lexical_backend: str = field(default_factory=lambda: os.environ.get("CITERIGHT_LEXICAL_BACKEND", "ts_rank_cd"))
    rerank_backend: str = field(default_factory=lambda: os.environ.get("CITERIGHT_RERANK_BACKEND", "lexical"))
    rerank_model_dir: str | None = field(default_factory=lambda: os.environ.get("CITERIGHT_RERANK_MODEL_DIR"))
    embed_model_dir: str | None = field(default_factory=lambda: os.environ.get("CITERIGHT_EMBED_MODEL_DIR"))
    use_local_embed: bool = field(
        default_factory=lambda: os.environ.get("CITERIGHT_USE_LOCAL_EMBED", "false").lower() == "true"
    )
    local_llm_url: str | None = field(default_factory=lambda: os.environ.get("CITERIGHT_LOCAL_LLM_URL"))
    models_config_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("CITERIGHT_MODELS_CONFIG", str(REPO_ROOT / "configs/models.yaml"))
        )
    )
    prices_config_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("CITERIGHT_PRICES_CONFIG", str(REPO_ROOT / "configs/prices.yaml"))
        )
    )
    trace_log_content: bool = field(
        default_factory=lambda: os.environ.get("CITERIGHT_TRACE_LOG_CONTENT", "false").lower() == "true"
    )
    otlp_endpoint: str | None = field(default_factory=lambda: os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"))
    default_model_alias: str = field(
        default_factory=lambda: os.environ.get("CITERIGHT_MODEL_ALIAS", "chat-default")
    )
    allowed_hosts: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            host.strip() for host in os.environ.get("CITERIGHT_ALLOWED_HOSTS", "").split(",") if host.strip()
        )
    )
    prompt_version: str = "v1"


def _endpoint_from_dict(raw: dict[str, Any]) -> ModelEndpointConfig:
    return ModelEndpointConfig(
        provider=str(raw["provider"]),
        model=str(raw["model"]),
        api_mode=str(raw.get("api_mode", "interactions")),
        base_url=str(raw["base_url"]) if raw.get("base_url") is not None else None,
        dimensions=int(raw["dimensions"]) if raw.get("dimensions") is not None else None,
        rpm_limit=int(raw.get("rpm_limit", 30)),
        tpm_limit=int(raw.get("tpm_limit", 250000)),
        timeout_s=float(raw.get("timeout_s", 20.0)),
    )


def load_models_config(path: Path | None = None) -> dict[str, AliasConfig]:
    """Load alias routing config from YAML."""
    target = path or REPO_ROOT / "configs/models.yaml"
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    aliases: dict[str, AliasConfig] = {}
    for name, cfg in data["aliases"].items():
        aliases[name] = AliasConfig(
            name=name,
            primary=_endpoint_from_dict(cfg["primary"]),
            fallbacks=tuple(_endpoint_from_dict(item) for item in cfg.get("fallbacks", [])),
        )
    return aliases


def load_price_table(path: Path | None = None) -> PriceTable:
    """Load dated USD/INR model list prices from YAML."""
    target = path or REPO_ROOT / "configs/prices.yaml"
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    models: dict[str, ModelPrice] = {}
    for model_name, raw in data["models"].items():
        models[model_name] = ModelPrice(
            model=model_name,
            provider=str(raw["provider"]),
            input_per_1m_usd=float(raw["input_per_1m_usd"]),
            cached_input_per_1m_usd=float(raw["cached_input_per_1m_usd"]),
            output_per_1m_usd=float(raw["output_per_1m_usd"]),
            free_tier_available=bool(raw.get("free_tier_available", False)),
            source=str(raw.get("source", "")),
        )
    return PriceTable(
        effective_date=str(data["effective_date"]),
        usd_to_inr=float(data["usd_to_inr"]),
        models=models,
    )
