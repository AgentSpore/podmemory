"""Public sample analysis requires both operator opt-in and per-request consent."""

import json
import httpx
import pytest
from podmemory.core.config import settings
from podmemory.services import vireonix

CHOICE = "vireonix:auto"
BODY = dict(model=CHOICE, text="Публичный материал", vireonix_consent=True)
RESULT = dict(
    title="Сад",
    tldr="Вода",
    key_insights=["Дождь"],
    flashcards=[{"q": "Где?", "a": "В саду"}],
)


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.setattr(vireonix, "budget", vireonix.Budget())
    monkeypatch.setattr(settings, "vireonix_enabled", True)
    monkeypatch.setattr(settings, "openrouter_api_key", "")
    calls = []

    async def send(client, request, **kwargs):
        calls.append(request)
        assert not client.trust_env and not client.follow_redirects
        assert str(request.url) == "https://vireonix.ai/v1/chat/completions"
        assert "authorization" not in request.headers
        payload = json.loads(request.content)
        assert payload["model"] == "auto"
        assert payload["messages"][-1]["content"] == BODY["text"]
        choice = {"message": {"content": json.dumps(RESULT)}, "finish_reason": "stop"}
        return httpx.Response(200, request=request, json={"choices": [choice]})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return calls


@pytest.mark.parametrize("route", ["analyze", "analyze-stream", "analyze-chapter"])
def test_choice_only(client, pilot, route):
    config = client.get("/api/config").json()
    assert config["models"][0]["id"] == config["default_model"] == ""
    assert config["models"][-1]["id"] == CHOICE
    url = "/api/" + route
    for value in (False, None, "true", 1):
        assert (
            client.post(url, json=BODY | dict(vireonix_consent=value)).status_code
            == 422
        )
    assert (
        client.post(url, json={"model": CHOICE, "text": "private"}).status_code == 422
    )
    assert not pilot
    response = client.post(url, json=BODY)
    assert response.status_code == 200 and CHOICE in response.text
    assert len(pilot) == 1


def test_disabled_and_catalog_collision(client, pilot, monkeypatch):
    async def catalog():
        return [{"id": CHOICE, "name": "Injected"}]

    monkeypatch.setattr("podmemory.api.analyze.fetch_free_models", catalog)
    monkeypatch.setattr(settings, "vireonix_enabled", False)
    monkeypatch.setattr(settings, "llm_model", CHOICE)
    assert CHOICE not in client.get("/api/config").text
    for body in (BODY, {"text": "private"}):
        assert client.post("/api/analyze", json=body).status_code == 502
    assert not pilot


@pytest.mark.parametrize("status", [0, 200, 302, 429, 503])
def test_no_fallback(client, pilot, monkeypatch, status):
    async def send(client, request, **kwargs):
        pilot.append(request)
        if not status:
            raise httpx.ReadTimeout("private-error")
        return httpx.Response(status, request=request, text="private-error")

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    response = client.post("/api/analyze-stream", json=BODY)
    assert response.text.count('"stage": "error"') == 1
    assert "private-error" not in response.text
    assert len(pilot) == 1


def test_no_truncation(client, pilot):
    response = client.post("/api/analyze", json=BODY | dict(text="Я" * 32001))
    assert response.status_code == 502 and "shorter" in response.text
    assert not pilot
