"""Public-only short analysis, one provider and explicit consent."""

import json
import httpx
import pytest
from podmemory.core.config import settings
from podmemory.services import apiaifree, readiness, vireonix

MODEL = "apiaifree:free-ai"
BODY = dict(model=MODEL, apiaifree_consent=True, text="Было 120 книг.")
SUMMARY = dict(
    title="Книги",
    tldr="120 книг",
    key_insights=["120 книг"],
    flashcards=[{"q": "Сколько?", "a": "120"}],
)


@pytest.fixture
def public(monkeypatch):
    monkeypatch.setattr(settings, "apiaifree_only", True)
    monkeypatch.setattr(apiaifree, "budget", vireonix.Budget(min_interval=1))
    monkeypatch.setattr(readiness, "monitor", readiness.Readiness())
    calls = []

    async def send(client, request, **kwargs):
        assert request.url.host == "api.apiaifree.com"
        assert not client.trust_env and not client.follow_redirects
        assert "authorization" not in request.headers
        calls.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(SUMMARY)},
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return calls


@pytest.mark.parametrize("consent", [False, 1, "true", None])
def test_strict_consent(client, consent):
    assert (
        client.post(
            "/api/analyze-stream", json=BODY | dict(apiaifree_consent=consent)
        ).status_code
        == 422
    )


def test_mutually_exclusive(client):
    assert (
        client.post("/api/analyze", json=BODY | dict(vireonix_consent=True)).status_code
        == 422
    )
    assert (
        client.post(
            "/api/analyze", json=BODY | dict(model="openrouter/free")
        ).status_code
        == 422
    )


def test_public_stream(client, public, monkeypatch):
    now = 100.0
    monkeypatch.setattr(
        apiaifree, "budget", vireonix.Budget(lambda: now, min_interval=1)
    )
    config = client.get("/api/config").json()
    assert config["default_model"] == ""
    assert [m["id"] for m in config["models"]] == ["", MODEL]
    response = client.post("/api/analyze-stream", json=BODY)
    events = [
        json.loads(line[5:])
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]
    assert events[-1]["stage"] == "done"
    assert events[-1]["data"]["flashcards"] == SUMMARY["flashcards"]
    assert events[-1]["data"]["model_used"] == MODEL
    assert len(public) == 1
    assert json.loads(public[0].content)["model"] == "free-ai"
    assert client.post("/api/analyze", json=BODY).status_code != 200
    assert len(public) == 1
    now += 1.0
    assert client.post("/api/analyze", json=BODY).status_code == 200
    assert len(public) == 2


def test_no_implicit_provider(client, public):
    assert client.post("/api/analyze", json={"text": "sample"}).status_code != 200
    assert not public


def test_readiness(client, public, monkeypatch):
    monkeypatch.setattr(settings, "groq_api_key", "")
    assert client.get("/ready").status_code == 200
    assert [r.url.path for r in public] == ["/v1/models"]


@pytest.mark.parametrize("status", [429, 502, 200])
def test_fail_closed(client, public, monkeypatch, status):
    async def fail(client, request, **kwargs):
        public.append(request)
        return httpx.Response(status, request=request, json={"error": "private-marker"})

    monkeypatch.setattr(httpx.AsyncClient, "send", fail)
    r = client.post("/api/analyze-stream", json=BODY)
    assert '"stage": "error"' in r.text and "private-marker" not in r.text
    assert len(public) == 1
    if status == 429:
        client.post("/api/analyze-stream", json=BODY)
        assert len(public) == 1


def test_disabled_blocks_before_extraction(client, monkeypatch):
    monkeypatch.setattr(settings, "apiaifree_only", False)

    def unexpected(*args, **kwargs):
        pytest.fail("disabled provider must not fetch a URL")

    monkeypatch.setattr("podmemory.api.analyze.check_url", unexpected)
    r = client.post(
        "/api/analyze-stream", json=BODY | dict(url="https://youtu.be/123456789ab")
    )
    assert "Choose an available analysis provider" in r.text


def test_rate_limit_recovers_after_interval():
    now = [10.0]
    limit = vireonix.Budget(lambda: now[0], min_interval=1)
    with limit.reserve():
        with pytest.raises(vireonix.Busy), limit.reserve():
            pytest.fail("second request admitted")
    now[0] += 1.01
    with limit.reserve():
        assert limit.available()


@pytest.mark.parametrize(
    ("alias", "keep_original", "accepted"),
    [
        ("120 книг", False, True),
        ("", False, False),
        (42, False, False),
        ("other", True, False),
    ],
)
def test_public_summary_alias(
    client, public, monkeypatch, alias, keep_original, accepted
):
    if not keep_original:
        monkeypatch.delitem(SUMMARY, "tldr")
    monkeypatch.setitem(SUMMARY, "tl;dr", alias)
    response = client.post("/api/analyze-stream", json=BODY)
    stages = [
        json.loads(line[5:])
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]
    assert len(public) == 1
    assert stages[-1]["stage"] == ("done" if accepted else "error")
    if accepted:
        assert stages[-1]["data"]["tldr"] == alias
        assert stages[-1]["data"]["flashcards"] == SUMMARY["flashcards"]


@pytest.mark.parametrize(
    ("names", "accepted"),
    [
        (["tl dr"], True),
        (["TL;DR"], True),
        (["tl_dr"], True),
        (["tl-dr"], True),
        (["tl dr", "tl;dr"], False),
        (["tl dr", "tldr"], False),
        (["tl dr", "additional"], False),
        (["tl dr extra"], False),
    ],
)
def test_public_summary_spelling(client, public, monkeypatch, names, accepted):
    monkeypatch.delitem(SUMMARY, "tldr")
    for name in names:
        monkeypatch.setitem(SUMMARY, name, "First in line.")
    response = client.post("/api/analyze", json=BODY)
    assert len(public) == 1
    if accepted:
        assert response.status_code == 200
        assert response.json()["tldr"] == "First in line."
    else:
        assert response.status_code == 502


@pytest.mark.parametrize("name", ["tldr", "tl dr", "q"])
def test_public_summary_duplicate_fields(client, public, monkeypatch, name):
    async def send(client, request, **kwargs):
        data = json.dumps(SUMMARY)
        if name == "tl dr":
            data = data.replace('"tldr":', '"tl dr":')
        data = data.replace(f'"{name}":', f'"{name}":"first","{name}":')
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": data}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    assert client.post("/api/analyze", json=BODY).status_code == 502
