"""Can the service produce a result: provider probes plus recent analysis outcomes.

In-memory state, which is enough for the single worker the image runs.
Logs carry a provider name and an error kind only.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import httpx
from loguru import logger

from ..core.config import settings
from . import apiaifree, vireonix

_OPENROUTER_PROBE = "https://openrouter.ai/api/v1/key"
_GROQ_PROBE = "https://api.groq.com/openai/v1/models"
_VIREONIX_PROBE = "https://vireonix.ai/v1/models"


class Readiness:
    FAILURE_LIMIT = 3
    PROBE_TTL = 240  # Outside callers cannot make us query providers more often.
    PROBE_TIMEOUT = 5

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._failures: dict[str, int] = {}
        self._probed_at: float | None = None
        self._probes_passed = False
        self._lock = asyncio.Lock()

    def record(self, outcome: str, provider: str, *, counted: bool = True) -> None:
        """Log one analysis. Only provider_failed counts and only ok resets the count."""
        logger.info("analysis outcome={} provider={}", outcome, provider)
        if not counted:
            return
        if outcome == "ok":
            self._failures.pop(provider, None)
        elif outcome == "provider_failed":
            self._failures[provider] = self._failures.get(provider, 0) + 1
            if self._failures[provider] >= self.FAILURE_LIMIT:
                logger.warning(
                    "readiness provider={} error=consecutive_failures", provider
                )

    async def ready(self) -> bool:
        async with self._lock:
            now = self._clock()
            if self._probed_at is None or now - self._probed_at >= self.PROBE_TTL:
                self._probes_passed = await self._probe_all()
                self._probed_at = self._clock()
        return self._probes_passed and self._can_analyze()

    def _can_analyze(self) -> bool:
        """Local state of the enabled providers, never cached with the probes."""
        if settings.apiaifree_only:
            return (
                apiaifree.budget.available()
                and self._failures.get("apiaifree", 0) < self.FAILURE_LIMIT
            )
        enabled = {
            "openrouter": bool(settings.openrouter_api_key),
            "groq": settings.groq_analysis_enabled,
            "vireonix": settings.vireonix_enabled,
        }
        if settings.vireonix_enabled and not vireonix.budget.available():
            logger.warning("readiness provider=vireonix error=paused_or_budget_spent")
            return False
        return not any(
            on and self._failures.get(name, 0) >= self.FAILURE_LIMIT
            for name, on in enabled.items()
        )

    async def _probe_all(self) -> bool:
        # Exactly what the real calls send, so a key they cannot use fails here too.
        openrouter = settings.openrouter_api_key
        transcription = settings.groq_api_key
        if settings.apiaifree_only:
            ok = await self._probe("apiaifree", apiaifree.MODELS_URL, None)
            return ok and (
                not transcription
                or await self._probe("groq_transcription", _GROQ_PROBE, transcription)
            )
        if not (
            openrouter or settings.groq_analysis_enabled or settings.vireonix_enabled
        ):
            logger.warning("readiness provider=none error=no_analysis_provider")
            return False
        probes = []
        if openrouter:
            probes.append(self._probe("openrouter", _OPENROUTER_PROBE, openrouter))
        if transcription:
            probes.append(self._probe("groq_transcription", _GROQ_PROBE, transcription))
        if settings.groq_analysis_enabled:
            key = settings.groq_analysis_key.strip()
            probes.append(self._probe("groq", _GROQ_PROBE, key))
        if settings.vireonix_enabled:
            probes.append(self._probe("vireonix", _VIREONIX_PROBE, None))
        return all(await asyncio.gather(*probes))

    async def _catalog_status(self, client: httpx.AsyncClient) -> int:
        """Reserve half the outer deadline for a single timeout retry."""
        try:
            async with asyncio.timeout(self.PROBE_TIMEOUT / 2):
                response = await client.get(apiaifree.MODELS_URL)
        except (TimeoutError, httpx.TimeoutException):
            logger.warning("readiness provider=apiaifree error=catalog_timeout_retry")
            response = await client.get(apiaifree.MODELS_URL)
        return response.status_code

    async def _probe(self, provider: str, url: str, key: str | None) -> bool:
        """Read-only probes share one deadline per provider. A key of None means the provider takes none."""
        if key == "":
            logger.warning("readiness provider={} error=missing_key", provider)
            return False
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            async with asyncio.timeout(self.PROBE_TIMEOUT):
                async with httpx.AsyncClient(
                    timeout=self.PROBE_TIMEOUT, trust_env=False, follow_redirects=False
                ) as client:
                    if provider == "apiaifree" and key is None:
                        status = await self._catalog_status(client)
                    else:
                        status = (await client.get(url, headers=headers)).status_code
        except (httpx.HTTPError, TimeoutError, ValueError) as exc:
            logger.warning(
                "readiness provider={} error={}", provider, type(exc).__name__
            )
            return False
        if status != 200:
            logger.warning("readiness provider={} error=http_{}", provider, status)
        return status == 200


monitor = Readiness()
