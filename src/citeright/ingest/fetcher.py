"""Polite 1 req/s HTTP fetcher respecting regulator reuse notices and SHA-256 caching."""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import httpx


class BlockedByAntiBotError(RuntimeError):
    """Raised when an upstream host serves a CAPTCHA or anti-bot HTML interstitial."""


class NonPdfResponseError(RuntimeError):
    """Raised when a URL expected to deliver a PDF returns non-PDF bytes."""


_ANTI_BOT_MARKERS: tuple[bytes, ...] = (
    b"captcha_audio",
    b"/tspd/",
    b"human visitor",
    b"g-recaptcha",
    b"hcaptcha",
    b"cf-turnstile",
    b"altcha",
)


def detect_anti_bot_challenge(data: bytes) -> str | None:
    """Return matched marker if payload contains a CAPTCHA or anti-bot challenge."""
    sample = data[:32768].lower()
    for marker in _ANTI_BOT_MARKERS:
        if marker in sample:
            return marker.decode("ascii", errors="ignore")
    return None


@dataclass(frozen=True, slots=True)
class FetchedArtifact:
    """Downloaded regulatory PDF or index artifact with SHA-256 provenance."""

    url: str
    local_path: Path
    sha256: str
    content_type: str
    from_cache: bool


class PoliteFetcher:
    """Rate-limited async downloader enforcing <= 1 req/s per host and SHA-256 cache."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        requests_per_second: float = 1.0,
        user_agent: str = "CiteRight/0.1 (regulatory compliance research)",
        timeout_seconds: float = 25.0,
    ) -> None:
        self._cache_dir = cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._min_interval = 1.0 / max(0.1, requests_per_second)
        self._user_agent = user_agent
        self._timeout = timeout_seconds
        self._last_request_by_host: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def _throttle(self, host: str) -> None:
        async with self._lock:
            now = time.monotonic()
            last = self._last_request_by_host.get(host, 0.0)
            wait = self._min_interval - (now - last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_request_by_host[host] = time.monotonic()

    async def fetch_bytes(
        self,
        url: str,
        *,
        filename: str | None = None,
        skip_body_download: bool = False,
        expect_pdf: bool | None = None,
    ) -> FetchedArtifact:
        """Fetch URL into local cache or return cached digest without re-downloading."""
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        target_name = filename or f"{url_hash}.bin"
        dest = self._cache_dir / target_name
        wants_pdf = (
            expect_pdf
            if expect_pdf is not None
            else (target_name.lower().endswith(".pdf") or url.lower().endswith(".pdf"))
        )

        if skip_body_download:
            meta_bytes = f"LINK_ONLY:{url}".encode()
            digest = hashlib.sha256(meta_bytes).hexdigest()
            return FetchedArtifact(
                url=url,
                local_path=dest,
                sha256=digest,
                content_type="text/uri-list",
                from_cache=True,
            )

        if dest.exists():
            existing = dest.read_bytes()
            if wants_pdf and not existing.lstrip().startswith(b"%PDF-"):
                marker = detect_anti_bot_challenge(existing)
                dest.unlink(missing_ok=True)
                if marker is not None:
                    raise BlockedByAntiBotError(f"Cached response for {url} contained anti-bot marker ({marker}).")
            else:
                digest = hashlib.sha256(existing).hexdigest()
                return FetchedArtifact(
                    url=url,
                    local_path=dest,
                    sha256=digest,
                    content_type="application/pdf" if dest.suffix.lower() == ".pdf" else "text/html",
                    from_cache=True,
                )

        parsed_host = httpx.URL(url).host
        await self._throttle(parsed_host)

        headers = {"User-Agent": self._user_agent}
        async with httpx.AsyncClient(timeout=self._timeout, follow_redirects=True) as client:
            resp = await client.get(url, headers=headers)
            resp.raise_for_status()
            data = resp.content
            ctype = resp.headers.get("content-type", "application/octet-stream")

        marker = detect_anti_bot_challenge(data)
        if marker is not None:
            raise BlockedByAntiBotError(
                f"Target host '{parsed_host}' gated {url} behind an anti-bot/CAPTCHA challenge ({marker})."
            )
        if wants_pdf and not data.lstrip().startswith(b"%PDF-"):
            raise NonPdfResponseError(f"Expected PDF bytes from {url}, got content-type {ctype!r}.")

        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        return FetchedArtifact(
            url=url,
            local_path=dest,
            sha256=digest,
            content_type=ctype,
            from_cache=False,
        )
