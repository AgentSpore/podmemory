"""One anonymous short summary for public material, without forwarding credentials."""

import asyncio
import json

import httpx

from ..schemas.short_summary import validate_summary
from . import vireonix

MODELS_URL = "https://api.apiaifree.com/v1/models"
_ENDPOINT = "https://api.apiaifree.com/v1/chat/completions"
budget = vireonix.Budget(min_interval=1)


def _public_summary(content: str) -> str:
    """Accept the observed spelling only when the canonical key is absent."""
    data = json.loads(content)
    if isinstance(data, dict) and "tl;dr" in data and "tldr" not in data:
        data["tldr"] = data.pop("tl;dr")
        content = json.dumps(data, ensure_ascii=False)
    return validate_summary(content)


async def analyze(text: str) -> str:
    if not text.strip():
        raise vireonix.Rejected
    if len(text.encode("utf-8")) > 64000:
        raise vireonix.TooLong
    payload = {
        "model": "free-ai",
        "messages": [
            {
                "role": "system",
                "content": vireonix.SUMMARY_PROMPT
                + " Use the literal key tldr. Do not introduce new terms, acronyms, "
                "translations or expansions absent from the source. Prefer direct wording.",
            },
            {"role": "user", "content": text},
        ],
        "stream": False,
        "max_tokens": 1600,
    }
    try:
        with budget.reserve():
            async with (
                asyncio.timeout(90),
                httpx.AsyncClient(
                    timeout=90, trust_env=False, follow_redirects=False
                ) as client,
            ):
                response = await client.post(_ENDPOINT, json=payload)
                if response.status_code == 429:
                    budget.pause(response.headers.get("Retry-After", ""))
                    raise vireonix.Throttled
        if response.status_code != 200:
            raise (
                vireonix.Unavailable
                if vireonix.is_provider_fault(response.status_code)
                else vireonix.Rejected
            )
        choice = response.json()["choices"][0]
        if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
            raise vireonix.BadAnswer
        return _public_summary(choice["message"]["content"])
    except (TimeoutError, httpx.HTTPError):
        raise vireonix.Unavailable from None
    except (ValueError, LookupError, TypeError, RecursionError, AttributeError):
        raise vireonix.BadAnswer from None
