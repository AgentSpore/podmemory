import json

import httpx
import pytest
from loguru import logger

from podmemory.core.config import settings
from podmemory.services import analyzer

MODEL = "llm7:gpt-oss:20b"
TOKEN = "llm7-synthetic-token"
TEXT = "Synthetic extracted text: the garden pump moves 40 litres per minute."
BODY = dict(model=MODEL, text=TEXT, llm7_consent=True)
RESULT = dict(
    title="Garden pump",
    tldr="The pump moves 40 litres per minute.",
    key_insights=["Flow is 40 litres per minute"],
    flashcards=[{"q": "How much does the pump move?", "a": "40 litres per minute"}],
)
ROUTES = ["analyze", "analyze-stream", "analyze-chapter"]


def ok(request):
    choice = {"message": {"content": json.dumps(RESULT)}, "finish_reason": "stop"}
    return httpx.Response(200, request=request, json={"choices": [choice]})


@pytest.fixture
def llm7(monkeypatch):
    monkeypatch.setattr(settings, "llm7_enabled", True)
    monkeypatch.setattr(settings, "llm7_token", TOKEN)
    monkeypatch.setattr(settings, "llm7_models", "gpt-oss:20b")
    monkeypatch.setattr(settings, "openrouter_api_key", "openrouter-synthetic")
    monkeypatch.setattr(settings, "llm_model", "free/model")
    monkeypatch.setattr(analyzer, "_analysis_cache", type(analyzer._analysis_cache)())

    async def catalog():
        return [{"id": "free/model", "name": "Free", "context_length": 1}]

    monkeypatch.setattr("podmemory.api.analyze.fetch_free_models", catalog)
    monkeypatch.setattr("podmemory.services.analyzer.filter_allowed_models",
                        lambda models, default: _allowed(models))
    state = type("State", (), {"calls": [], "reply": staticmethod(ok)})()

    async def send(client, request, **kwargs):
        state.calls.append(request)
        if request.url.host == "api.llm7.io":
            assert not client.trust_env and not client.follow_redirects
        return state.reply(request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return state


async def _allowed(models):
    return [m for m in models if m == "free/model"]


def test_config_lists_llm7_only_when_enabled(client, llm7, monkeypatch):
    config = client.get("/api/config").json()
    assert config["default_model"] == "free/model"
    assert config["models"][-1] == {"id": MODEL, "name": "LLM7 · gpt-oss:20b"}
    monkeypatch.setattr(settings, "llm7_token", "")
    assert "llm7:" not in client.get("/api/config").text
    monkeypatch.setattr(settings, "llm7_token", TOKEN)
    monkeypatch.setattr(settings, "llm7_enabled", False)
    assert "llm7:" not in client.get("/api/config").text


@pytest.mark.parametrize("route", ROUTES)
def test_summary_and_cards_through_existing_flow(client, llm7, route):
    response = client.post("/api/" + route, json=BODY)
    assert response.status_code == 200
    if route == "analyze-stream":
        done = [json.loads(line[6:]) for line in response.text.splitlines()
                if line.startswith("data: ") and '"done"' in line][-1]
        result = done["data"]
    else:
        result = response.json()
    assert result["tldr"] == RESULT["tldr"]
    assert result["flashcards"][0]["a"] == "40 litres per minute"
    assert result["model_used"] == MODEL
    assert len(llm7.calls) == 1
    request = llm7.calls[0]
    assert str(request.url) == "https://api.llm7.io/v1/chat/completions"
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    payload = json.loads(request.content)
    assert payload["model"] == "gpt-oss:20b"
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    assert payload["messages"][1]["content"] == TEXT
    assert set(payload) == {"model", "messages", "stream", "max_tokens", "response_format"}


@pytest.mark.parametrize("route", ROUTES)
def test_requires_explicit_choice_and_consent(client, llm7, route):
    url = "/api/" + route
    for value in (False, None, "true", 1):
        assert client.post(url, json=BODY | dict(llm7_consent=value)).status_code == 422
    assert client.post(url, json={"model": MODEL, "text": TEXT}).status_code == 422
    assert client.post(url, json={"text": TEXT, "llm7_consent": True}).status_code == 422
    assert not llm7.calls


def test_urls_are_never_sent(client, llm7):
    body = BODY | dict(url="https://example.com/private", text="")
    for route in ("analyze", "analyze-stream"):
        assert client.post("/api/" + route, json=body).status_code == 422
    assert not llm7.calls


@pytest.mark.parametrize("model", ["llm7:other-model", "llm7:", "llm7:GPT-OSS:20B"])
def test_unknown_models_rejected_before_sending(client, llm7, model):
    response = client.post("/api/analyze", json=BODY | dict(model=model))
    assert response.status_code == 502
    assert not llm7.calls


def test_missing_configuration(client, llm7, monkeypatch):
    monkeypatch.setattr(settings, "llm7_token", "  ")
    response = client.post("/api/analyze", json=BODY)
    assert response.status_code == 502
    assert not llm7.calls


@pytest.mark.parametrize(
    ("reply", "hint"),
    [
        (lambda r: httpx.Response(401, request=r, text="raw-provider-detail"), "PM_LLM7_TOKEN"),
        (lambda r: httpx.Response(429, request=r, headers={"Retry-After": "90"},
                                  text="raw-provider-detail"), "in about 2 minutes"),
        (lambda r: httpx.Response(429, request=r, text="raw-provider-detail"), "quota is exhausted"),
        (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("raw-provider-detail")), "did not answer in time"),
        (lambda r: httpx.Response(200, request=r, text="{not json raw-provider-detail"), "no usable summary"),
        (lambda r: httpx.Response(200, request=r, json={"choices": [{"message": {"content": json.dumps(
            RESULT | {"flashcards": []})}, "finish_reason": "stop"}]}), "no usable summary"),
        (lambda r: httpx.Response(200, request=r, json={"choices": []}), "no usable summary"),
        (lambda r: httpx.Response(503, request=r, text="raw-provider-detail"), "try again later"),
    ],
)
def test_actionable_errors_without_retry_or_leak(client, llm7, reply, hint):
    llm7.reply = reply
    lines = []
    sink = logger.add(lambda m: lines.append(str(m)), level="DEBUG")
    try:
        plain = client.post("/api/analyze", json=BODY)
        stream = client.post("/api/analyze-stream", json=BODY)
    finally:
        logger.remove(sink)
    assert plain.status_code == 502
    assert hint in plain.json()["detail"]
    assert stream.text.count('"stage": "error"') == 1 and '"stage": "done"' not in stream.text
    assert len(llm7.calls) == 2
    assert all("llm7.io" in str(c.url) for c in llm7.calls)
    logged = "\n".join(lines) + plain.text + stream.text
    for secret in ("raw-provider-detail", TOKEN, TEXT):
        assert secret not in logged


def test_openrouter_stays_default_and_isolated(client, llm7):
    llm7.reply = lambda r: httpx.Response(200, request=r, json={"choices": [
        {"message": {"content": json.dumps(RESULT)}, "finish_reason": "stop"}]})
    response = client.post("/api/analyze", json={"text": TEXT})
    assert response.status_code == 200
    assert response.json()["model_used"] != MODEL
    assert [c.url.host for c in llm7.calls] == ["openrouter.ai"]
    assert "authorization" in llm7.calls[0].headers
    assert TOKEN not in llm7.calls[0].headers["authorization"]


def _llm7_sent(call):
    return json.loads(call.content)["messages"][1]["content"]


def test_cache_isolates_documents_with_a_shared_prefix(client, llm7):
    shared = "Synthetic shared preamble. " * 300
    first, second = shared + "Pump A moves 40 litres.", shared + "Pump B moves 90 litres."
    for text in (first, second, first):
        assert client.post("/api/analyze", json=BODY | dict(text=text)).status_code == 200
    assert [_llm7_sent(c) for c in llm7.calls] == [first, second]


def test_cache_isolates_models_of_one_provider(client, llm7, monkeypatch):
    monkeypatch.setattr(settings, "llm7_models", "gpt-oss:20b,mistral-small")
    for model in (MODEL, "llm7:mistral-small", MODEL, "llm7:mistral-small"):
        response = client.post("/api/analyze", json=BODY | dict(model=model))
        assert response.json()["model_used"] == model
    assert [json.loads(c.content)["model"] for c in llm7.calls] == ["gpt-oss:20b", "mistral-small"]


def test_cache_never_serves_another_providers_result(client, llm7):
    assert client.post("/api/analyze", json={"text": TEXT}).json()["model_used"] == "free/model"
    assert client.post("/api/analyze", json=BODY).json()["model_used"] == MODEL
    assert [c.url.host for c in llm7.calls] == ["openrouter.ai", "api.llm7.io"]


@pytest.mark.parametrize("route", ROUTES)
def test_pasted_text_request_matches_the_privacy_notice(client, llm7, route):
    pasted = "Synthetic pasted note: the kettle boils in 3 minutes."
    assert client.post("/api/" + route, json=BODY | dict(text=pasted)).status_code == 200
    (call,) = llm7.calls
    assert call.url.host == "api.llm7.io"
    assert _llm7_sent(call) == pasted
    assert set(call.headers) & {"cookie", "referer", "x-forwarded-for"} == set()
    assert "http" not in call.content.decode().replace("https://api.llm7.io", "")


def test_extracted_text_is_sent_without_its_source(client, llm7):
    extracted = "Synthetic chapter extracted from a local PDF: bees visit 50 flowers."
    body = BODY | dict(text=extracted, source_type="pdf")
    assert client.post("/api/analyze-stream", json=body).status_code == 200
    (call,) = llm7.calls
    assert _llm7_sent(call) == extracted
    assert ".pdf" not in call.content.decode() and "source_type" not in call.content.decode()


def test_cache_is_separate_per_provider(client, llm7):
    assert client.post("/api/analyze", json=BODY).json()["model_used"] == MODEL
    assert client.post("/api/analyze", json={"text": TEXT}).json()["model_used"] == "free/model"
    assert [c.url.host for c in llm7.calls] == ["api.llm7.io", "openrouter.ai"]
    assert client.post("/api/analyze", json=BODY).json()["model_used"] == MODEL
    assert len(llm7.calls) == 2


def test_llm7_model_never_becomes_openrouter_default(client, llm7, monkeypatch):
    monkeypatch.setattr(settings, "llm_model", MODEL)
    assert client.get("/api/config").json()["default_model"] == "free/model"
    response = client.post("/api/analyze", json={"text": TEXT, "model": ""})
    assert response.status_code == 502
    assert not llm7.calls
