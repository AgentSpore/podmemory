"""Exercise the free router through the analysis entry point without network calls."""

import json
from collections import OrderedDict

import httpx
import pytest

from podmemory.services import analyzer, model_catalog
from podmemory.services.transcript import from_user_paste

ROUTER = "openrouter/free"
BACKUP = "example/study:free"
STUDY = {
    "title": "Pollination",
    "tldr": "Bees carry pollen.",
    "key_insights": ["Pollen moves between flowers."],
    "flashcards": [{"q": "What do bees carry?", "a": "Pollen."}],
}
GOOD = {"choices": [{"message": {"content": json.dumps(STUDY)}}]}


@pytest.fixture
def router(monkeypatch):
    monkeypatch.setattr(analyzer.settings, "openrouter_api_key", "test-only")
    monkeypatch.setattr(analyzer.settings, "llm_model", ROUTER)
    monkeypatch.setattr(analyzer, "_analysis_cache", OrderedDict())
    monkeypatch.setattr(model_catalog, "_models_cache", None)
    calls = []
    replies = []
    catalog = [
        {
            "id": name,
            "pricing": {"prompt": price, "completion": price},
            "architecture": {"output_modalities": ["text"]},
            "context_length": 32768,
        }
        for name, price in [
            ("a/paid:free", "1"),
            (analyzer.GROQ_CHOICE, "0"),
            (analyzer.VIREONIX_CHOICE, "0"),
            (BACKUP, "0"),
            ("z/another:free", "0"),
        ]
    ]

    catalog.insert(
        0,
        {
            **catalog[-1],
            "id": "a/request-fee:free",
            "pricing": {"prompt": "0", "completion": "0", "request": "0.5"},
        },
    )

    async def send(client, request, **kwargs):
        assert request.url.host == "openrouter.ai"
        if request.url.path == "/api/v1/models":
            return httpx.Response(200, request=request, json={"data": catalog})
        calls.append(json.loads(request.content)["model"])
        status, body = replies.pop(0)
        return httpx.Response(status, request=request, json=body)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return calls, replies


@pytest.mark.asyncio
async def test_transient_router_failure_uses_current_free_catalog(router):
    calls, replies = router
    replies.extend([(503, {}), (200, GOOD)])
    result = await analyzer.analyze_transcript(from_user_paste("Bees carry pollen."))
    assert calls == [ROUTER, BACKUP]
    assert result["model_used"] == BACKUP
    assert result["flashcards"] == STUDY["flashcards"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "cards", [[], [{"q": " ", "a": "x"}], [{"q": "x"}], ["not a card"]]
)
async def test_invalid_flashcards_never_reach_cache(router, cards):
    calls, replies = router
    invalid = json.dumps({**STUDY, "flashcards": cards})
    replies.extend(
        [(200, {"choices": [{"message": {"content": invalid}}]}), (200, GOOD)]
    )
    transcript = from_user_paste("Bees carry pollen.")
    for _ in range(2):
        result = await analyzer.analyze_transcript(transcript)
        assert result["flashcards"] == STUDY["flashcards"]
    assert calls == [ROUTER, BACKUP]


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [401, 402, 403, 429])
@pytest.mark.parametrize("embedded", [True, False])
async def test_account_policy_or_quota_error_does_not_retry(router, code, embedded):
    calls, replies = router
    replies.append((200 if embedded else code, {"error": {"code": code}}))
    with pytest.raises(analyzer.AnalysisError) as caught:
        await analyzer.analyze_transcript(from_user_paste("Bees carry pollen."))
    assert caught.value.status == code
    assert isinstance(caught.value, analyzer.ProviderAccessError) == (code == 401)
    assert calls == [ROUTER]


@pytest.mark.asyncio
async def test_two_failures_stop_without_caching_an_error(router):
    calls, replies = router
    replies.extend([(502, {}), (503, {}), (200, GOOD)])
    transcript = from_user_paste("Bees carry pollen.")
    with pytest.raises(analyzer.AnalysisError):
        await analyzer.analyze_transcript(transcript)
    assert calls == [ROUTER, BACKUP]
    result = await analyzer.analyze_transcript(transcript)
    assert calls == [ROUTER, BACKUP, ROUTER]
    assert result["model_used"] == ROUTER


@pytest.mark.asyncio
async def test_moderated_content_cannot_trigger_another_route(router):
    calls, replies = router
    blocked = {
        "choices": [{"finish_reason": "content_filter", "message": {"content": ""}}]
    }
    replies.extend([(200, blocked), (200, GOOD)])
    with pytest.raises(analyzer.AnalysisError) as caught:
        await analyzer.analyze_transcript(from_user_paste("Bees carry pollen."))
    assert caught.value.outcome == "refused"
    assert calls == [ROUTER]


@pytest.mark.asyncio
async def test_cache_separates_similar_material_and_video_context(router):
    calls, replies = router
    replies.extend([(200, GOOD)] * 4)
    prefix = "A common introduction. " * 250
    for end, kind, start in [
        ("A", "text", 0),
        ("B", "text", 0),
        ("B", "video", 0),
        ("B", "video", 60),
    ]:
        material = from_user_paste(prefix + end)
        material.segments = [{"start": start, "text": end}]
        result = await analyzer.analyze_transcript(material, source_type=kind)
        assert result["source_type"] == kind
    assert len(calls) == 4
