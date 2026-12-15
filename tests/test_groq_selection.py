"""PodMemory only sends text to Groq when the operator and user both opt in."""

import json

import httpx
import pytest

from podmemory.core.config import settings

CHOICE = "groq:openai/gpt-oss-20b"
ANSWER = {
    "title": "Сад",
    "tldr": "В баке осталось 600 литров воды.",
    "key_insights": ["Вода нужна для полива."],
    "flashcards": [{"q": "Сколько литров в баке?", "a": "600 литров."}],
}


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.setattr(settings, "groq_analysis_enabled", True)
    monkeypatch.setattr(settings, "groq_analysis_key", "synthetic-only")
    monkeypatch.setattr(settings, "openrouter_api_key", "")
    calls = []

    async def send(client, request, **kwargs):
        calls.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(ANSWER)},
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return calls


@pytest.mark.parametrize("flag,key", [(False, "unused"), (True, ""), (True, "  ")])
def test_disabled_and_missing_credentials(client, pilot, monkeypatch, flag, key):
    monkeypatch.setattr(settings, "groq_analysis_enabled", flag)
    monkeypatch.setattr(settings, "groq_analysis_key", key)
    monkeypatch.setattr("podmemory.api.analyze.fetch_free_models", reserved_catalog)
    assert CHOICE not in client.get("/api/config").text
    response = client.post("/api/analyze", json={"model": CHOICE, "text": "Short text"})
    assert response.status_code == 502
    assert not pilot


async def reserved_catalog():
    return [{"id": CHOICE, "name": "Untrusted entry"}]


def test_catalog_cannot_enable_or_default_to_groq(client, pilot, monkeypatch):
    monkeypatch.setattr("podmemory.api.analyze.fetch_free_models", reserved_catalog)
    response = client.get("/api/config")
    assert "synthetic-only" not in response.text
    data = response.json()
    assert data["models"][0]["id"] == data["default_model"] != CHOICE
    assert data["models"][-1]["id"] == CHOICE
    assert "Groq" in data["models"][-1]["name"]
    assert client.post("/api/analyze", json={"text": "Short text"}).status_code == 502
    assert not pilot


@pytest.mark.parametrize("route", ["analyze", "analyze-chapter", "analyze-stream"])
def test_explicit_groq_works_without_openrouter(client, pilot, route):
    response = client.post(
        "/api/" + route, json={"model": CHOICE, "text": "В баке 600 литров."}
    )
    assert response.status_code == 200
    if route == "analyze-stream":
        events = [
            json.loads(s[6:])
            for s in response.text.splitlines()
            if s.startswith("data: ")
        ]
        assert events[-1]["stage"] == "done"
        result = events[-1]["data"]
    else:
        result = response.json()
    assert result["model_used"] == CHOICE
    assert result["flashcards"] == ANSWER["flashcards"]
    assert len(pilot) == 1
    assert pilot[0].url.host == "api.groq.com"


def test_rate_limit_stays_with_selected_provider(client, pilot, monkeypatch):
    async def limited(client, request, **kwargs):
        pilot.append(request)
        return httpx.Response(429, request=request, text="private-provider-detail")

    monkeypatch.setattr(httpx.AsyncClient, "send", limited)
    response = client.post(
        "/api/analyze-stream", json={"model": CHOICE, "text": "Text"}
    )
    assert len(pilot) == 1
    assert '"stage": "error"' in response.text
    assert '"stage": "done"' not in response.text
    assert "private-provider-detail" not in response.text


@pytest.mark.parametrize("enabled", [False, True])
def test_configured_default_survives_catalog_outage(client, pilot, monkeypatch, enabled):
    monkeypatch.setattr(settings, "groq_analysis_enabled", enabled)
    monkeypatch.setattr(settings, "llm_model", "configured/default")
    monkeypatch.setattr(settings, "openrouter_api_key", "synthetic-only")
    monkeypatch.setattr("podmemory.api.analyze.fetch_free_models", reserved_catalog)
    data = client.get("/api/config").json()
    assert data["models"][0]["id"] == data["default_model"] == "configured/default"
    assert sum(m["id"] == CHOICE for m in data["models"]) == int(enabled)


@pytest.mark.asyncio
async def test_auto_video_metadata(pilot):
    from podmemory.services.analyzer import analyze_transcript
    from podmemory.services.transcript import Transcript

    transcript = Transcript("Short text", [], "youtube_auto", "en")
    assert (await analyze_transcript(transcript, CHOICE))["source_type"] == "video"


def test_preserve_markdown_in_valid_json(client, pilot, monkeypatch):
    example = "Use ```json for structured examples."
    monkeypatch.setitem(ANSWER, "tldr", example)
    response = client.post("/api/analyze", json={"model": CHOICE, "text": "Short text"})
    assert response.json()["tldr"] == example
