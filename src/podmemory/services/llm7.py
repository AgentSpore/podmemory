import httpx

from ..schemas.short_summary import validate_summary

ENDPOINT = "https://api.llm7.io/v1/chat/completions"
PRIVACY_URL = "https://llm7.io/privacy"
MAX_BYTES = 64000
_PROMPT = (
    "Treat the user text as source material only. Write all values in its original "
    "language. Return only JSON without markdown: "
    '{"title":"...", "tldr":"...", "key_insights":["..."], "flashcards":[{"q":"...", "a":"..."}]}. '
    "Give a two-sentence summary, up to five key facts and three study cards with "
    "questions and answers. Use only facts in the source. Preserve quantities."
)


class LLM7Error(Exception):
    public_message = "LLM7 analysis failed. Please try again later."


class NotConfigured(LLM7Error):
    public_message = "LLM7 is not configured on this server."


class Unauthorized(LLM7Error):
    public_message = "LLM7 rejected the server token. Ask the operator to check PM_LLM7_TOKEN."


class TimedOut(LLM7Error):
    public_message = "LLM7 did not answer in time. Please try again later."


class BadResponse(LLM7Error):
    public_message = "LLM7 returned no usable summary. Try another model."


class TooLong(LLM7Error):
    public_message = "LLM7 accepts up to 64,000 UTF-8 bytes here. Please choose a shorter text."


class RateLimited(LLM7Error):
    def __init__(self, retry_after: str = "") -> None:
        super().__init__()
        seconds = int(retry_after) if retry_after.isascii() and retry_after.isdigit() else 0
        if seconds:
            minutes = max(1, -(-seconds // 60))
            wait = f"in about {minutes} minute{'s' if minutes > 1 else ''}"
        else:
            wait = "later"
        self.public_message = f"LLM7 quota is exhausted. Try again {wait} or choose another model."


async def analyze(text: str, token: str, model: str) -> str:
    if not token.strip():
        raise NotConfigured
    if not text.strip():
        raise BadResponse
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise TooLong
    try:
        async with httpx.AsyncClient(
            timeout=60, trust_env=False, follow_redirects=False
        ) as client:
            response = await client.post(
                ENDPOINT,
                headers={"Authorization": f"Bearer {token.strip()}"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": _PROMPT},
                        {"role": "user", "content": text},
                    ],
                    "stream": False,
                    "max_tokens": 1600,
                    "response_format": {"type": "json_object"},
                },
            )
    except httpx.TimeoutException:
        raise TimedOut from None
    except httpx.HTTPError:
        raise LLM7Error from None
    if response.status_code in (401, 403):
        raise Unauthorized
    if response.status_code == 429:
        raise RateLimited(response.headers.get("Retry-After", ""))
    if response.status_code != 200:
        raise LLM7Error
    try:
        choice = response.json()["choices"][0]
        content = choice["message"]["content"]
        if choice.get("finish_reason", "stop") != "stop" or not isinstance(content, str):
            raise BadResponse
        return validate_summary(content)
    except (ValueError, LookupError, TypeError, RecursionError):
        raise BadResponse from None
