"""Readiness answers whether providers can produce a result, not whether the process lives."""

import asyncio
import json
from typing import TypedDict

import httpx
import pytest
from loguru import logger

from podmemory.core.config import settings
from podmemory.schemas.analysis import VIREONIX_CHOICE
from podmemory.services import analyzer, model_catalog, readiness, vireonix
from podmemory.services.analyzer import GROQ_CHOICE, AnalysisError
from podmemory.services.transcript import from_user_paste

KEY = "synthetic-openrouter-key"
RESULT = {
    "title": "Garden",
    "tldr": "Water",
    "key_insights": ["Rain"],
    "flashcards": [{"q": "Where?", "a": "Garden"}],
}
GOOD = {
    "choices": [{"message": {"content": json.dumps(RESULT)}, "finish_reason": "stop"}]
}


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture(autouse=True)
def monitor(monkeypatch, clock):
    fresh = readiness.Readiness(clock=clock)
    monkeypatch.setattr(readiness, "monitor", fresh)
    monkeypatch.setattr(vireonix, "budget", vireonix.Budget())
    analyzer._analysis_cache.clear()
    return fresh


@pytest.fixture(autouse=True)
def providers(monkeypatch):
    monkeypatch.setattr(settings, "openrouter_api_key", KEY)
    monkeypatch.setattr(settings, "groq_api_key", "synthetic-transcription-key")
    monkeypatch.setattr(settings, "groq_analysis_enabled", True)
    monkeypatch.setattr(settings, "groq_analysis_key", "synthetic-analysis-key")
    monkeypatch.setattr(settings, "vireonix_enabled", True)


class WireState(TypedDict):
    calls: list[httpx.Request]
    status: int
    body: object


class RouterState(TypedDict):
    free: list[str]
    answers: dict[str, tuple[int, object]]
    catalog: int


@pytest.fixture
def wire(monkeypatch):
    """Offline provider boundary: status 0 is a dropped connection, -1 hangs."""
    state: WireState = {"calls": [], "status": 200, "body": GOOD}

    async def send(client, request, **kwargs):
        state["calls"].append(request)
        if request.method == "GET" and request.url.path != "/api/v1/models":
            assert not client.trust_env and not client.follow_redirects
        await asyncio.sleep(10 if state["status"] == -1 else 0)
        if not state["status"]:
            raise httpx.ConnectError("private-detail")
        return httpx.Response(state["status"], request=request, json=state["body"])

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return state


@pytest.fixture
def journal():
    lines = []
    sink = logger.add(lines.append, format="{message}")
    yield lines
    logger.remove(sink)


def test_all_providers_answer(client, wire):
    response = client.get("/ready")
    assert (response.status_code, response.json()) == (200, {"ready": True})
    assert sorted(str(r.url) for r in wire["calls"]) == [
        "https://api.groq.com/openai/v1/models",
        "https://api.groq.com/openai/v1/models",
        "https://openrouter.ai/api/v1/key",
        "https://vireonix.ai/v1/models",
    ]
    assert {r.headers.get("Authorization") for r in wire["calls"]} == {
        None,
        f"Bearer {KEY}",
        "Bearer synthetic-analysis-key",
        "Bearer synthetic-transcription-key",
    }


@pytest.mark.parametrize("status", [0, -1, 302, 401, 403, 429, 503])
def test_provider_refuses(client, wire, journal, monkeypatch, status):
    monkeypatch.setattr(readiness.Readiness, "PROBE_TIMEOUT", 0.05)
    wire.update(status=status, body={"error": "private-detail"})
    response = client.get("/ready")
    assert (response.status_code, response.json()) == (503, {"ready": False})
    exposed = str(response.headers) + response.text
    assert not any(
        name in exposed.lower() for name in ("openrouter", "groq", "vireonix")
    )
    log = "".join(journal)
    assert "provider=openrouter" in log
    assert KEY not in log and "private-detail" not in log and "://" not in log


def test_redirect_is_not_followed(client, monkeypatch):
    calls = []

    async def redirect(transport, request):
        calls.append(request.url.path)
        return httpx.Response(302, headers={"Location": "/elsewhere"}, request=request)

    # Below the client, so that httpx's own redirect handling is what gets tested.
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", redirect)
    assert client.get("/ready").status_code == 503
    assert len(calls) == 4 and "/elsewhere" not in calls


def test_transcription_key_alone_is_checked(client, monkeypatch):
    async def answer(client_, request, **kwargs):
        bad = (
            request.headers.get("Authorization") == "Bearer synthetic-transcription-key"
        )
        return httpx.Response(401 if bad else 200, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", answer)
    assert client.get("/ready").status_code == 503


@pytest.mark.parametrize("transcription_key", ["", "synthetic-transcription-key"])
def test_no_analysis_provider(client, wire, monkeypatch, transcription_key):
    monkeypatch.setattr(settings, "openrouter_api_key", "")
    monkeypatch.setattr(settings, "groq_api_key", transcription_key)
    monkeypatch.setattr(settings, "groq_analysis_enabled", False)
    monkeypatch.setattr(settings, "vireonix_enabled", False)
    assert client.get("/ready").status_code == 503


def test_enabled_groq_analysis_without_key(client, wire, monkeypatch):
    monkeypatch.setattr(settings, "groq_analysis_key", " ")
    assert client.get("/ready").status_code == 503


@pytest.mark.asyncio
async def test_concurrent_requests_share_one_probe(monitor, wire, clock):
    assert all(await asyncio.gather(*(monitor.ready() for _ in range(20))))
    assert len(wire["calls"]) == 4
    wire["status"] = 401
    clock.now += monitor.PROBE_TTL - 1
    assert await monitor.ready()
    assert len(wire["calls"]) == 4
    clock.now += 1
    assert not await monitor.ready()
    assert len(wire["calls"]) == 8


@pytest.mark.parametrize(
    "outcomes, ready",
    [
        (["provider_failed"] * 2, True),
        (["provider_failed"] * 3, False),
        (["provider_failed", "provider_failed", "ok", "provider_failed"], True),
        (
            [
                "provider_failed",
                "bad_answer",
                "provider_failed",
                "refused",
                "provider_failed",
            ],
            False,
        ),
        (["bad_answer", "refused"] * 3, True),
    ],
)
@pytest.mark.parametrize("provider", ["openrouter", "groq", "vireonix"])
@pytest.mark.asyncio
async def test_failure_streak(monitor, wire, clock, provider, outcomes, ready):
    for outcome in outcomes:
        monitor.record(outcome, provider)
    for other in {"openrouter", "groq", "vireonix"} - {provider}:
        monitor.record("ok", other)
    clock.now += 7 * 24 * 3600
    assert await monitor.ready() is ready


@pytest.mark.asyncio
async def test_vireonix_pause_and_budget(monitor, wire, monkeypatch, clock):
    budget = vireonix.Budget(clock=clock)
    monkeypatch.setattr(vireonix, "budget", budget)
    with budget.reserve(), budget.reserve():
        assert await monitor.ready()
    budget.pause("120")
    assert not await monitor.ready()
    clock.now += 120
    assert await monitor.ready()
    for _ in range(58):
        with budget.reserve():
            pass
    assert not await monitor.ready()
    monkeypatch.setattr(settings, "vireonix_enabled", False)
    assert await monitor.ready()


@pytest.mark.parametrize("route", ["analyze", "analyze-stream", "analyze-chapter"])
@pytest.mark.parametrize("status, outcome", [(200, "ok"), (503, "provider_failed")])
def test_every_path_records(client, wire, journal, route, status, outcome):
    wire["status"] = status
    body = {"model": VIREONIX_CHOICE, "text": "visitor-text", "vireonix_consent": True}
    client.post("/api/" + route, json=body)
    lines = [line for line in journal if line.startswith("analysis outcome=")]
    assert lines == [f"analysis outcome={outcome} provider=vireonix\n"]
    assert "visitor-text" not in "".join(journal)


@pytest.mark.parametrize(
    "model, status, outcome",
    [
        ("", 200, "ok"),
        ("", 0, "provider_failed"),
        ("", 401, "provider_failed"),
        ("", 403, "provider_failed"),
        ("", 429, "provider_failed"),
        ("", 500, "provider_failed"),
        ("", 400, "refused"),
        ("unknown/model", 200, "refused"),
        (GROQ_CHOICE, 200, "ok"),
        (GROQ_CHOICE, 401, "provider_failed"),
        (GROQ_CHOICE, 413, "refused"),
        (VIREONIX_CHOICE, 0, "provider_failed"),
        (VIREONIX_CHOICE, 429, "provider_failed"),
        (VIREONIX_CHOICE, 413, "refused"),
        (VIREONIX_CHOICE, 503, "provider_failed"),
    ],
)
@pytest.mark.asyncio
async def test_classification(wire, journal, monkeypatch, model, status, outcome):
    async def only_default(models, default):
        return [name for name in models if name == default]

    monkeypatch.setattr(analyzer, "filter_allowed_models", only_default)
    wire["status"] = status
    try:
        await analyzer.analyze_transcript(from_user_paste("sample"), model)
    except AnalysisError:
        assert outcome != "ok"
    name = {GROQ_CHOICE: "groq", VIREONIX_CHOICE: "vireonix"}.get(model, "openrouter")
    assert f"analysis outcome={outcome} provider={name}\n" in journal


@pytest.mark.parametrize("model", ["", GROQ_CHOICE, VIREONIX_CHOICE])
@pytest.mark.parametrize(
    "body",
    [
        {},
        {"choices": [{"message": {"content": "not json"}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": "{}"}, "finish_reason": "length"}]},
    ],
)
@pytest.mark.asyncio
async def test_unusable_answer(wire, journal, model, body):
    wire["body"] = body
    with pytest.raises(AnalysisError):
        await analyzer.analyze_transcript(from_user_paste("sample"), model)
    assert any("outcome=bad_answer" in line for line in journal)


@pytest.mark.asyncio
async def test_visitor_errors_are_not_failures(wire, journal, monkeypatch):
    with pytest.raises(AnalysisError):
        await analyzer.analyze_transcript(from_user_paste("x" * 70000), VIREONIX_CHOICE)
    with pytest.raises(AnalysisError):
        await analyzer.analyze_transcript(from_user_paste("x" * 6000), GROQ_CHOICE)
    monkeypatch.setattr(vireonix.budget, "_active", 2)
    with pytest.raises(AnalysisError):
        await analyzer.analyze_transcript(from_user_paste("sample"), VIREONIX_CHOICE)
    assert sum("outcome=refused" in line for line in journal) == 3
    assert not wire["calls"]


@pytest.mark.asyncio
async def test_cache_hit_keeps_the_streak(monitor, wire, journal):
    text = from_user_paste("sample")
    await analyzer.analyze_transcript(text)
    for _ in range(3):
        monitor.record("provider_failed", "openrouter")
    await analyzer.analyze_transcript(text)
    assert "analysis outcome=ok provider=cache\n" in journal
    assert not await monitor.ready()


DEFAULT, PICKED = settings.llm_model, "picked/free-model"
ACCOUNT_AND_MODEL_FAULTS = [401, 402, 403, 404, 408, 429, 503]


@pytest.fixture
def catalog(monkeypatch):
    async def all_allowed(models, default):
        return models

    monkeypatch.setattr(analyzer, "filter_allowed_models", all_allowed)


async def fail_times(count, model=""):
    for number in range(count):
        with pytest.raises(AnalysisError):
            await analyzer.analyze_transcript(
                from_user_paste(f"sample {number}"), model
            )


@pytest.mark.parametrize("model", ["", GROQ_CHOICE, VIREONIX_CHOICE])
@pytest.mark.parametrize("status", [402, 404, 408])
@pytest.mark.asyncio
async def test_dead_provider_turns_unready(
    monitor, wire, journal, catalog, model, status
):
    wire["status"] = status
    await fail_times(3, model)
    wire["status"] = 200
    assert sum("outcome=provider_failed" in line for line in journal) == 3
    assert not await monitor.ready()


@pytest.mark.parametrize(
    "status, counted",
    [(status, status in (401, 402)) for status in ACCOUNT_AND_MODEL_FAULTS]
    + [(0, False)],
)
@pytest.mark.asyncio
async def test_picked_model_counts_account_faults_only(
    monitor, wire, journal, catalog, status, counted
):
    wire["status"] = status
    await fail_times(3, PICKED)
    wire["status"] = 200
    assert (
        sum("outcome=provider_failed provider=openrouter" in line for line in journal)
        == 3
    )
    assert await monitor.ready() is not counted


@pytest.mark.parametrize("model", ["", DEFAULT])
@pytest.mark.parametrize("status", [*ACCOUNT_AND_MODEL_FAULTS, 0])
@pytest.mark.asyncio
async def test_default_model_counts_all_but_moderation(
    monitor, wire, catalog, model, status
):
    wire["status"] = status
    await fail_times(3, model)
    wire["status"] = 200
    assert await monitor.ready() is (status == 403)


@pytest.mark.parametrize("model, cleared", [("", True), (PICKED, False)])
@pytest.mark.asyncio
async def test_only_default_success_clears(monitor, wire, catalog, model, cleared):
    for _ in range(3):
        monitor.record("provider_failed", "openrouter")
    await analyzer.analyze_transcript(from_user_paste("sample"), model)
    assert await monitor.ready() is cleared


@pytest.mark.parametrize(
    "code, outcome",
    [
        (402, "provider_failed"),
        (502, "provider_failed"),
        (400, "refused"),
        ("502", "bad_answer"),
        (None, "bad_answer"),
    ],
)
@pytest.mark.asyncio
async def test_error_inside_200(wire, journal, catalog, code, outcome):
    wire["body"] = {"error": {"code": code, "message": "private-marker"}}
    with pytest.raises(AnalysisError) as caught:
        await analyzer.analyze_transcript(from_user_paste("sample"))
    assert f"analysis outcome={outcome} provider=openrouter\n" in journal
    assert caught.value.public_message == "Analysis failed. Try a different model."
    assert "private-marker" not in "".join(journal) + str(caught.value)


@pytest.mark.parametrize("route", ["analyze", "analyze-stream", "analyze-chapter"])
@pytest.mark.parametrize(
    "status, public",
    [
        (400, "Analysis failed. Try a different model."),
        (401, "Analysis is temporarily unavailable. Please try again later."),
        (402, "Analysis failed. Try a different model."),
    ],
)
def test_provider_body_stays_private(
    client, wire, journal, catalog, route, status, public
):
    wire.update(status=status, body={"error": {"message": "private-marker"}})
    response = client.post("/api/" + route, json={"text": "visitor-text"})
    assert public in response.text
    assert f"({status})" in "".join(journal)
    assert "private-marker" not in "".join(journal) + response.text


def test_transport_error_text_stays_private():
    error = analyzer._as_analysis_error(
        httpx.LocalProtocolError("Illegal header private-marker")
    )
    assert "private-marker" not in str(error)
    assert error.outcome == "provider_failed"


@pytest.mark.parametrize("model", ["", GROQ_CHOICE, VIREONIX_CHOICE])
@pytest.mark.asyncio
async def test_cancelled_analysis_is_logged(
    monitor, journal, monkeypatch, catalog, model
):
    async def hang(client, request, **kwargs):
        await asyncio.sleep(30)

    monkeypatch.setattr(httpx.AsyncClient, "send", hang)
    for _ in range(3):
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.02):
                await analyzer.analyze_transcript(from_user_paste("sample"), model)
    lines = [line for line in journal if line.startswith("analysis outcome=")]
    name = {GROQ_CHOICE: "groq", VIREONIX_CHOICE: "vireonix"}.get(model, "openrouter")
    assert lines == [f"analysis outcome=refused provider={name}\n"] * 3
    assert not monitor._failures


@pytest.mark.asyncio
async def test_probe_sends_the_keys_of_the_real_calls(
    monitor, wire, monkeypatch, catalog
):
    for name in ("openrouter_api_key", "groq_api_key", "groq_analysis_key"):
        monkeypatch.setattr(settings, name, f" {name} ")
    await monitor.ready()
    probed = {r.headers.get("Authorization") for r in wire["calls"]}
    wire["calls"].clear()
    await analyzer.analyze_transcript(from_user_paste("sample"))
    await analyzer.analyze_transcript(from_user_paste("sample"), GROQ_CHOICE)
    assert {r.headers["Authorization"] for r in wire["calls"]} <= probed
    assert "Bearer  groq_api_key " in probed


@pytest.fixture
def openrouter(monkeypatch):
    """Answer each model by name over a public catalog of the given free models."""
    state: RouterState = {
        "free": ["aaa/free", "bbb/free", analyzer.FALLBACK_MODELS[1]],
        "answers": {},
        "catalog": 0,
    }
    free = {"pricing": {"prompt": "0", "completion": "0"}}
    free["architecture"] = {"output_modalities": ["text"]}

    async def send(client, request, **kwargs):
        if request.url.path == "/api/v1/models":
            state["catalog"] += 1
            data = [{"id": name, **free} for name in state["free"]]
            return httpx.Response(200, request=request, json={"data": data})
        if request.method == "GET":
            return httpx.Response(200, request=request, json={})
        model = json.loads(request.content)["model"]
        status, body = state["answers"].get(model, (200, GOOD))
        return httpx.Response(status, request=request, json=body)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr(model_catalog, "_models_cache", None)
    monkeypatch.setattr(settings, "vireonix_enabled", False)
    monkeypatch.setattr(settings, "groq_analysis_enabled", False)
    return state


@pytest.mark.parametrize("picked, ready", [(None, 503), ("bbb/free", 200)])
def test_preselected_model_is_ours(client, openrouter, picked, ready):
    failing = ("aaa/free", "bbb/free", analyzer.FALLBACK_MODELS[1])
    openrouter["answers"] = {name: (429, {}) for name in failing}
    preselected = client.get("/api/config").json()["default_model"]
    assert preselected == "aaa/free" != DEFAULT
    for number in range(3):
        body = {"text": f"sample {number}", "model": picked or preselected}
        assert client.post("/api/analyze", json=body).status_code == 502
    assert client.get("/ready").status_code == ready
    assert openrouter["catalog"] == 1


def test_unreadable_catalog_leaves_only_the_configured_model(openrouter, monkeypatch):
    monkeypatch.setattr(model_catalog, "_models_cache", [])
    assert analyzer._is_our_model(DEFAULT) and analyzer._is_our_model("")
    assert not analyzer._is_our_model("aaa/free")
    assert not openrouter["catalog"]


CUT_OFF = {
    "choices": [
        {"finish_reason": "error", "error": {"code": 502}, "message": {"content": ""}}
    ]
}
UNUSABLE = {"choices": [{"message": {"content": "sorry"}}]}


@pytest.mark.parametrize(
    "first, fallback, outcome, ready",
    [
        ((503, {}), (403, {}), "provider_failed", False),
        ((503, {}), (200, UNUSABLE), "provider_failed", False),
        ((404, {}), (400, {}), "provider_failed", False),
        ((200, UNUSABLE), (429, {}), "bad_answer", True),
        ((403, {}), (404, {}), "provider_failed", True),
        (
            (403, {}),
            (402, {}),
            "provider_failed",
            True,
        ),  # Forbidden stops before billing.
        ((503, {}), (402, {}), "provider_failed", False),
        ((503, {}), (401, {}), "provider_failed", False),
        ((400, {}), (503, {}), "refused", True),
        ((200, CUT_OFF), (200, UNUSABLE), "provider_failed", False),
        ((503, {}), (200, GOOD), "ok", True),
    ],
)
@pytest.mark.asyncio
async def test_first_attempt_decides(
    monitor, openrouter, journal, first, fallback, outcome, ready
):
    openrouter["answers"] = {DEFAULT: first, analyzer.FALLBACK_MODELS[1]: fallback}
    for number in range(3):
        try:
            await analyzer.analyze_transcript(from_user_paste(f"sample {number}"))
        except AnalysisError:
            assert outcome != "ok"
    assert journal.count(f"analysis outcome={outcome} provider=openrouter\n") == 3
    assert await monitor.ready() is ready


@pytest.mark.asyncio
async def test_visitor_still_gets_the_last_error(openrouter):
    openrouter["answers"] = {DEFAULT: (503, {}), analyzer.FALLBACK_MODELS[1]: (400, {})}
    with pytest.raises(AnalysisError, match="400"):
        await analyzer.analyze_transcript(from_user_paste("sample"))


@pytest.mark.parametrize("alternative", [True, False])
def test_stream_offers_only_enabled_alternative(
    client, wire, catalog, monkeypatch, alternative
):
    monkeypatch.setattr(settings, "vireonix_enabled", alternative)
    monkeypatch.setattr(settings, "groq_analysis_enabled", False)
    wire["status"] = 401
    response = client.post("/api/analyze-stream", json={"text": "visitor-text"})
    events = [
        json.loads(line[5:])
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]
    assert events[-1]["stage"] == "error"
    assert (
        events[-1].get("data", {}).get("recovery") == "select_provider"
    ) is alternative
    assert len([r for r in wire["calls"] if r.method == "POST"]) == 1
    assert "visitor-text" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("attempt", [1, 2])
@pytest.mark.parametrize("status", [403, None])
async def test_refusal_stops_model_chain(monkeypatch, attempt, status):
    calls = []

    async def call(model, messages):
        calls.append(model)
        if len(calls) < attempt:
            raise AnalysisError("Temporary", status=503)
        raise AnalysisError(
            "Denied",
            status=status,
            outcome="refused" if status is None else "provider_failed",
        )

    async def allow(models, default):
        return models

    monkeypatch.setattr(analyzer, "_call_llm", call)
    monkeypatch.setattr(analyzer, "filter_allowed_models", allow)
    with pytest.raises(AnalysisError, match="Denied"):
        await analyzer._analyze_with_models(
            ["a", "b", "c"], [], from_user_paste("test"), "video"
        )
    assert calls == ["a", "b"][:attempt]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("responses", "expected"),
    [
        (["timeout", 200], True),
        (["timeout", "timeout"], False),
        (["timeout", 503], False),
        ([429], False),
        ([503], False),
        ([200], True),
    ],
)
async def test_public_probe_timeout(monitor, monkeypatch, responses, expected):
    monkeypatch.setattr(settings, "apiaifree_only", True)
    monkeypatch.setattr(settings, "groq_api_key", "")
    calls = []

    async def send(client, request, **kwargs):
        assert request.method == "GET"
        assert str(request.url) == "https://api.apiaifree.com/v1/models"
        assert not request.content and "authorization" not in request.headers
        result = responses[len(calls)]
        calls.append(result)
        if result == "timeout":
            raise httpx.ReadTimeout("catalog timeout")
        return httpx.Response(result, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    results = await asyncio.gather(*(monitor.ready() for _ in range(10)))
    assert results == [expected] * 10
    assert calls == responses


@pytest.mark.asyncio
async def test_public_probe_shares_one_deadline(monitor, monkeypatch):
    monkeypatch.setattr(settings, "apiaifree_only", True)
    monkeypatch.setattr(settings, "groq_api_key", "")
    monkeypatch.setattr(monitor, "PROBE_TIMEOUT", 0.3)
    calls = []

    async def hang(client, request, **kwargs):
        calls.append(request.method)
        await asyncio.Event().wait()

    monkeypatch.setattr(httpx.AsyncClient, "send", hang)
    async with asyncio.timeout(0.45):
        assert not await monitor.ready()
    assert calls == ["GET", "GET"]
