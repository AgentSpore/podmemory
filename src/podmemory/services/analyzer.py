"""LLM-based content analysis: video/article/book → structured knowledge extraction."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections import OrderedDict

import httpx
from loguru import logger

from ..core.config import settings
from ..schemas.analysis import PUBLIC_CHOICE, VIREONIX_CHOICE, AnalysisResponse
from . import apiaifree, groq_analysis, readiness, vireonix
from .transcript import Transcript
from .model_catalog import (
    cached_free_models,
    fetch_free_models,
    filter_allowed_models,
    preselected_model,
)

FREE_ROUTER = "openrouter/free"
GROQ_CHOICE = "groq:openai/gpt-oss-20b"
_ACCOUNT_STATUSES = (401, 402)  # Our key or balance, whichever model was asked.

_VIDEO_PROMPT = """You are PodMemory — an expert knowledge extraction AI.
Your job: take a video transcript and extract maximum learning value from it.

Rules:
- LANGUAGE: Detect the language of the content. Write ALL output in that SAME language.
- Be precise, analytical, and thorough
- Flashcards should test understanding, not just recall
- Timestamps MUST be within the actual video duration (provided below). Do NOT invent timestamps beyond the video length.
- Action items should be concrete and actionable
- Scale output to content length: short content gets fewer insights/cards, long ones get more

Return ONLY valid JSON (no markdown fences):
{
  "title": "Brief descriptive title",
  "tldr": "2-3 sentence summary of the core message",
  "key_insights": ["Insight 1", "Insight 2", "..."],
  "flashcards": [{"q": "Question testing understanding", "a": "Clear answer"}, ...],
  "timestamps": [{"time": "0:00", "label": "Introduction"}, {"time": "2:30", "label": "Key concept"}, ...],
  "action_items": ["Concrete actionable step", "..."],
  "tags": ["topic1", "topic2"],
  "difficulty": "beginner|intermediate|advanced"
}

Generate 10-20 flashcards, 5-10 key insights, relevant timestamps, and 3-5 action items.
Quality over quantity — each flashcard should test real understanding."""

_TEXT_PROMPT = """You are PodMemory — an expert knowledge extraction AI.
Your job: take an article or book text and extract maximum learning value from it.

Rules:
- LANGUAGE: Detect the language of the content. Write ALL output in that SAME language.
- Be precise, analytical, and thorough
- Flashcards should test understanding, not just recall
- Do NOT generate timestamps — this is text content, not video
- Extract key vocabulary terms with clear definitions
- Pick the most memorable and insightful quotes from the text
- Action items should be concrete and actionable
- Scale output to content length: short articles get fewer insights/cards, books get more

Return ONLY valid JSON (no markdown fences):
{
  "title": "Brief descriptive title",
  "tldr": "2-3 sentence summary of the core message",
  "key_insights": ["Insight 1", "Insight 2", "..."],
  "flashcards": [{"q": "Question testing understanding", "a": "Clear answer"}, ...],
  "vocabulary": [{"term": "Key concept", "definition": "Clear explanation"}, ...],
  "quotes": ["Most memorable quote from the text", "..."],
  "action_items": ["Concrete actionable step", "..."],
  "tags": ["topic1", "topic2"],
  "difficulty": "beginner|intermediate|advanced"
}

Generate 10-20 flashcards, 5-10 key insights, 5-10 vocabulary terms, 3-5 quotes, and 3-5 action items.
Quality over quantity — each flashcard should test real understanding."""

FALLBACK_MODELS = [
    "google/gemini-2.0-flash-001",
    "meta-llama/llama-3.3-8b-instruct:free",
    "mistralai/mistral-small-3.1-24b-instruct:free",
]

_analysis_cache: OrderedDict[str, tuple[dict, float]] = OrderedDict()
_CACHE_MAX = 50
_CACHE_TTL = 3600


class AnalysisError(Exception):
    public_message = "Analysis failed. Try a different model."

    def __init__(
        self,
        message: str,
        *,
        outcome: str = "bad_answer",
        status: int | None = None,
        public_message: str = "",
    ) -> None:
        super().__init__(message)
        self.outcome = outcome  # Or "provider_failed", "refused": see readiness.
        self.status = status  # The provider's status code, when it sent one.
        if public_message:
            self.public_message = public_message


class ProviderAccessError(AnalysisError):
    """All configured models share the same provider credentials."""

    public_message = "Analysis is temporarily unavailable. Please try again later."


def _cache_key(transcript: Transcript, model: str, source_type: str) -> str:
    """Separate complete inputs, including the timing used for video prompts."""
    last_start = transcript.segments[-1].get("start") if transcript.segments else None
    context = (model, source_type, transcript.source, transcript.language, last_start)
    digest = hashlib.sha256(json.dumps(context).encode())
    digest.update(transcript.text.encode())
    return digest.hexdigest()


def _cache_get(key: str) -> dict | None:
    if key in _analysis_cache:
        result, ts = _analysis_cache[key]
        if time.time() - ts < _CACHE_TTL:
            _analysis_cache.move_to_end(key)
            return result
        del _analysis_cache[key]
    return None


def _cache_put(key: str, result: dict):
    _analysis_cache[key] = (result, time.time())
    if len(_analysis_cache) > _CACHE_MAX:
        _analysis_cache.popitem(last=False)


def smart_truncate(text: str, max_chars: int = 14000) -> str:
    """Truncate long content preserving beginning + end at sentence boundaries."""
    if len(text) <= max_chars:
        return text

    head_budget = int(max_chars * 0.7)
    tail_budget = max_chars - head_budget - 100

    head = text[:head_budget]
    last_sentence = max(
        head.rfind(". "), head.rfind("! "), head.rfind("? "), head.rfind("\n")
    )
    if last_sentence > head_budget * 0.5:
        head = head[: last_sentence + 1]

    tail = text[-tail_budget:]
    sentence_positions = [
        pos
        for pos in (tail.find(". "), tail.find("! "), tail.find("? "), tail.find("\n"))
        if pos >= 0
    ]
    first_sentence = min(sentence_positions) if sentence_positions else tail_budget
    if first_sentence < tail_budget * 0.5:
        tail = tail[first_sentence + 2 :]

    omitted = len(text) - len(head) - len(tail)
    return f"{head}\n\n[... {omitted} characters omitted ...]\n\n{tail}"


def _status_error(code: int) -> AnalysisError:
    """Keep the code only: the provider's body must not reach exceptions or logs."""
    if code == 401:
        return ProviderAccessError(
            "Analysis provider rejected authorization (401).",
            outcome="provider_failed",
            status=401,
        )
    outcome = "provider_failed" if vireonix.is_provider_fault(code) else "refused"
    return AnalysisError(f"LLM error ({code})", outcome=outcome, status=code)


async def _call_llm(model: str, messages: list[dict]) -> str:
    async with httpx.AsyncClient(timeout=90) as client:
        resp = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": 4000,
            },
        )

        if resp.status_code != 200:
            # The status decides: an error page need not be JSON.
            raise _status_error(resp.status_code)

        body = resp.json()
        error = body.get("error") or body["choices"][0].get("error")
        if error:
            code = error.get("code") if isinstance(error, dict) else None
            if isinstance(code, int):
                raise _status_error(code)
            raise AnalysisError("LLM error inside a 200 response")
        choice = body["choices"][0]
        if choice.get("finish_reason") == "content_filter" or choice["message"].get(
            "refusal"
        ):
            raise AnalysisError("Model refused the request", outcome="refused")
        return choice["message"]["content"]


def _parse_llm_response(
    content: str, model: str, transcript: Transcript, source_type: str
) -> dict:
    # Strip only outer Markdown fences. Code examples inside JSON are study material.
    fenced = re.fullmatch(
        r"\s*```(?:json)?\s*(.*?)\s*```\s*", content, re.DOTALL | re.IGNORECASE
    )
    if fenced:
        content = fenced.group(1)
    try:
        analysis = AnalysisResponse.model_validate_json(content)
    except ValueError:
        # Validation details can contain private text echoed by the model.
        raise AnalysisError("Invalid analysis response") from None
    if not analysis.flashcards or any(
        not card.q.strip() or not card.a.strip() for card in analysis.flashcards
    ):
        raise AnalysisError("LLM returned empty flashcards")

    result = analysis.model_dump()
    if "difficulty" not in analysis.model_fields_set:
        result["difficulty"] = "intermediate"
    result["source_type"] = source_type
    result["model_used"] = model
    result["transcript_source"] = transcript.source
    result["transcript_language"] = transcript.language
    result["transcript_length"] = len(transcript.text)

    return result


def _build_video_prompt(transcript: Transcript, text: str) -> tuple[str, str]:
    """Build system + user prompts for video content."""
    duration_sec = 0
    if transcript.segments:
        last = transcript.segments[-1]
        duration_sec = int(last.get("start", 0)) + 10
    if not duration_sec:
        duration_sec = max(10, len(transcript.text) // 15)

    duration_str = f"{duration_sec // 60}:{duration_sec % 60:02d}"

    user_prompt = f"""Analyze this video transcript and extract knowledge:

Source: {transcript.source}
Language: {transcript.language}
Video duration: {duration_str} ({duration_sec} seconds)

IMPORTANT: All timestamps must be between 0:00 and {duration_str}.

---
{text}
---

Generate a comprehensive analysis with flashcards for spaced repetition."""

    return _VIDEO_PROMPT, user_prompt


def _build_text_prompt(transcript: Transcript, text: str) -> tuple[str, str]:
    """Build system + user prompts for article/book content."""
    word_count = len(text.split())

    user_prompt = f"""Analyze this text and extract knowledge:

Source: {transcript.source}
Language: {transcript.language}
Length: ~{word_count} words

---
{text}
---

Generate a comprehensive analysis with flashcards, vocabulary terms, and memorable quotes for retention."""

    return _TEXT_PROMPT, user_prompt


async def _public_summary(transcript: Transcript, source_type: str) -> dict:
    try:
        content = await apiaifree.analyze(transcript.text)
    except vireonix.Unavailable as exc:
        message = "API AI Free is unavailable. Please try again later."
        if isinstance(exc, vireonix.TooLong):
            message = exc.public_message
        raise AnalysisError(
            "Public summary failed", outcome=exc.outcome, public_message=message
        ) from None
    return _parse_llm_response(content, PUBLIC_CHOICE, transcript, source_type)


async def _analyze_vireonix(transcript: Transcript, source_type: str) -> dict:
    if not settings.vireonix_enabled:
        raise ProviderAccessError("Vireonix is disabled.", outcome="refused")
    try:
        content = await vireonix.analyze(transcript.text)
    except vireonix.Unavailable as exc:
        raise AnalysisError(
            "Vireonix analysis failed",
            outcome=exc.outcome,
            public_message=exc.public_message,
        ) from None
    return _parse_llm_response(content, VIREONIX_CHOICE, transcript, source_type)


async def _analyze_groq(transcript: Transcript, source_type: str) -> dict:
    if not settings.groq_analysis_available:
        raise ProviderAccessError("Groq analysis is unavailable.", outcome="refused")
    try:
        content = await groq_analysis.analyze(
            transcript.text, settings.groq_analysis_key.strip()
        )
    except groq_analysis.GroqError as exc:
        raise AnalysisError(
            "Groq analysis failed",
            outcome=exc.outcome,
            public_message=exc.public_message,
        ) from None
    return _parse_llm_response(content, GROQ_CHOICE, transcript, source_type)


def _is_our_model(model: str) -> bool:
    """Configured or preselected by the page, as opposed to a visitor's own pick."""
    reserved = {PUBLIC_CHOICE, GROQ_CHOICE, VIREONIX_CHOICE}
    preselected = preselected_model(cached_free_models(), settings.llm_model, reserved)
    return (model or settings.llm_model) in (settings.llm_model, preselected)


def _counts_against(exc: AnalysisError, provider: str, model: str) -> bool:
    """A visitor picks OpenRouter's model. 403 may be moderation of the visitor's text."""
    if provider != "openrouter" or exc.status in _ACCOUNT_STATUSES:
        return True
    return exc.status != 403 and _is_our_model(model)


async def analyze_transcript(
    transcript: Transcript, model: str = "", source_type: str = ""
) -> dict:
    """Analyze content. source_type: 'video' (default), 'article', 'pdf', 'text'."""
    provider = {
        PUBLIC_CHOICE: "apiaifree",
        VIREONIX_CHOICE: "vireonix",
        GROQ_CHOICE: "groq",
    }.get(model, "openrouter")
    try:
        result, cached = await _analyze(transcript, model, source_type)
    except asyncio.CancelledError:
        readiness.monitor.record("refused", provider)
        raise
    except AnalysisError as exc:
        counted = _counts_against(exc, provider, model)
        readiness.monitor.record(exc.outcome, provider, counted=counted)
        raise
    if cached:
        # Says nothing about the provider now, so the failure streak stays as it is.
        logger.info("analysis outcome=ok provider=cache")
    else:
        counted = provider != "openrouter" or _is_our_model(model)
        readiness.monitor.record("ok", provider, counted=counted)
    return result


def _source_kind(source: str) -> str:
    if source in {"youtube_auto", "youtube_manual"}:
        return "video"
    return "video" if "groq_whisper" in source or "subtitles" in source else "text"


async def _analyze(
    transcript: Transcript, model: str, source_type: str
) -> tuple[dict, bool]:
    """Return the analysis and whether it came from the cache."""
    source_type = source_type or _source_kind(transcript.source)

    if settings.apiaifree_only or model == PUBLIC_CHOICE:
        if not settings.apiaifree_only or model != PUBLIC_CHOICE:
            raise AnalysisError("Model is not available.", outcome="refused")
        return await _public_summary(transcript, source_type), False
    if model == VIREONIX_CHOICE:
        return await _analyze_vireonix(transcript, source_type), False
    if model == GROQ_CHOICE:
        return await _analyze_groq(transcript, source_type), False

    used_model = model or settings.llm_model
    if used_model in {PUBLIC_CHOICE, GROQ_CHOICE, VIREONIX_CHOICE}:
        raise AnalysisError("Provider requires explicit selection.", outcome="refused")
    if not await filter_allowed_models([used_model], settings.llm_model):
        raise AnalysisError("Model is not available.", outcome="refused")
    if not settings.openrouter_api_key:
        raise ProviderAccessError(
            "No API key configured. Set PM_OPENROUTER_API_KEY or OPENROUTER_API_KEY.",
            outcome="refused",
        )

    ck = _cache_key(transcript, used_model, source_type)
    cached = _cache_get(ck)
    if cached:
        logger.info("Cache hit for model={}", used_model)
        return cached, True

    text = smart_truncate(transcript.text)
    if source_type == "video":
        system_prompt, user_prompt = _build_video_prompt(transcript, text)
    else:
        system_prompt, user_prompt = _build_text_prompt(transcript, text)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    models_to_try = [used_model] + [m for m in FALLBACK_MODELS if m != used_model]
    result = await _analyze_with_models(
        models_to_try, messages, transcript, source_type
    )
    _cache_put(ck, result)
    return result, False


def _as_analysis_error(exc: Exception) -> AnalysisError:
    """Wrap a failed attempt. Transport errors blame the provider, the rest its answer."""
    if isinstance(exc, AnalysisError):
        return exc
    if isinstance(exc, json.JSONDecodeError):
        return AnalysisError(f"Failed to parse LLM response as JSON: {exc}")
    # The type name only: a transport error message can quote the Authorization header.
    message = (
        "LLM request timed out."
        if isinstance(exc, httpx.TimeoutException)
        else f"Failed to connect to AI: {type(exc).__name__}"
    )
    outcome = "provider_failed" if isinstance(exc, httpx.HTTPError) else "bad_answer"
    return AnalysisError(message, outcome=outcome)


def _final_error(errors: list[AnalysisError]) -> AnalysisError:
    """The last error for the visitor, carrying the verdict readiness should count.

    That verdict is the requested model's, unless any attempt hit our account.
    """
    deciding = next((e for e in errors if e.status in _ACCOUNT_STATUSES), errors[0])
    last = errors[-1]
    last.outcome, last.status = deciding.outcome, deciding.status
    return last


async def _fallback_candidates(models: list[str], error: AnalysisError) -> list[str]:
    """Resolve alternatives only on failure, keeping the free router strictly free."""
    if models[0] != FREE_ROUTER:
        return await filter_allowed_models(models[1:], settings.llm_model)
    if error.status not in (None, 408, 500, 502, 503, 504):
        return []
    # Reserve room for the truncated source, prompt and 4,000 output tokens.
    for entry in await fetch_free_models():
        name, context = entry["id"], entry["context_length"]
        if (
            isinstance(name, str)
            and name.endswith(":free")
            and isinstance(context, int)
            and context >= 20_000
        ):
            return [name]
    return []


async def _analyze_with_models(
    models_to_try: list[str],
    messages: list[dict],
    transcript: Transcript,
    source_type: str,
) -> dict:
    errors: list[AnalysisError] = []
    candidates = models_to_try[:1]
    while candidates:
        model = candidates.pop(0)
        try:
            content = await _call_llm(model, messages)
            return _parse_llm_response(content, model, transcript, source_type)
        except ProviderAccessError:
            raise
        except Exception as exc:
            error = _as_analysis_error(exc)
            errors.append(error)

        if error.status == 403 or (error.outcome == "refused" and error.status is None):
            break
        if len(errors) == 1:
            candidates = await _fallback_candidates(models_to_try, error)
        if candidates:
            logger.warning("Model {} failed: {} — trying next", model, error)

    raise _final_error(errors)
