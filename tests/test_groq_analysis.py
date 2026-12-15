"""Validate the Groq boundary without contacting a provider."""

import json
from typing import TypedDict

import httpx
import pytest

from podmemory.services.groq_analysis import GroqError, TooLongError, analyze

pytestmark = pytest.mark.asyncio
VALID = dict(
    title="Дождь",
    tldr="Сад получил воду.",
    key_insights=["400 л"],
    flashcards=[{"q": "Сколько?", "a": "400 л"}],
)


class Provider(TypedDict):
    calls: list[httpx.Request]
    status: int
    content: str


@pytest.fixture
def provider(monkeypatch):
    state: Provider = {"calls": [], "status": 200, "content": json.dumps(VALID)}

    async def send(client, request, **kwargs):
        state["calls"].append(request)
        assert not client.trust_env and not client.follow_redirects
        if state["status"] == 0:
            raise httpx.ReadTimeout("private detail")
        return httpx.Response(
            state["status"],
            request=request,
            headers={"Location": "https://example.org"},
            json={"choices": [{"message": {"content": state["content"]}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return state


async def test_exact_limit(provider):
    text = "Я" * 2750
    assert json.loads(await analyze(text, "fixture")) == VALID
    (request,) = provider["calls"]
    assert str(request.url) == "https://api.groq.com/openai/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer fixture"
    payload = json.loads(request.content)
    assert payload["model"] == "openai/gpt-oss-20b"
    assert payload["messages"][-1] == {"role": "user", "content": text}
    schema = payload["response_format"]["json_schema"]
    assert schema["strict"]
    assert not schema["schema"]["additionalProperties"]
    assert set(schema["schema"]["required"]) == set(VALID)


async def test_invalid_input(provider):
    with pytest.raises(TooLongError):
        await analyze("Я" * 2750 + "!", "fixture")
    with pytest.raises(GroqError):
        await analyze("x", " ")
    with pytest.raises(GroqError):
        await analyze(" ", "fixture")
    assert not provider["calls"]


@pytest.mark.parametrize("status", [0, 302, 401, 429, 503])
async def test_no_retry_or_diagnostic_leak(provider, status):
    provider.update(status=status, content="private detail")
    with pytest.raises(GroqError) as err:
        await analyze("sample", "fixture")
    assert len(provider["calls"]) == 1
    assert "private" not in err.value.public_message + str(err.value)
    assert "fixture" not in err.value.public_message + str(err.value)


@pytest.mark.parametrize(
    "bad",
    [
        {"title": 1},
        {"tldr": " "},
        {"other": True},
        {"key_insights": [""]},
        {"key_insights": []},
        {"flashcards": []},
        {"flashcards": [{"q": "Q", "a": " "}]},
        {"flashcards": [{"q": "Q", "a": "A", "extra": 1}]},
    ],
)
async def test_reject_bad_content(provider, bad):
    provider["content"] = json.dumps(VALID | bad)
    with pytest.raises(GroqError):
        await analyze("sample", "fixture")


@pytest.mark.parametrize("content", ["malformed", "null", "[]"])
async def test_invalid_json(provider, content):
    provider["content"] = content
    with pytest.raises(GroqError):
        await analyze("sample", "fixture")
