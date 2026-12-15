"""One process, synthetic load and no external network."""

import asyncio

import httpx
import pytest

from podmemory.core.config import settings
from podmemory.services import vireonix


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(vireonix, "budget", vireonix.Budget(lambda: now[0]))
    return now


def test_window_counts_failures_and_expires_individually(clock):
    for i in range(60):
        clock[0] = i
        with pytest.raises(RuntimeError), vireonix.budget.reserve():
            raise RuntimeError
    clock[0] = 3599.99
    with pytest.raises(vireonix.Busy), vireonix.budget.reserve():
        pytest.fail()
    clock[0] = 3600
    with vireonix.budget.reserve():
        pass
    with pytest.raises(vireonix.Busy), vireonix.budget.reserve():
        pytest.fail()


@pytest.mark.asyncio
async def test_two_inflight_cancellation_releases_slot(clock, monkeypatch):
    calls = []
    ready = asyncio.Event()
    release = asyncio.Event()

    async def send(client, request, **kwargs):
        calls.append(request)
        if len(calls) == 2:
            ready.set()
        await release.wait()
        return httpx.Response(503, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    jobs = [asyncio.create_task(vireonix.analyze("sample")) for _ in range(2)]
    await asyncio.wait_for(ready.wait(), 2)
    with pytest.raises(vireonix.Busy):
        await vireonix.analyze("third")
    assert len(calls) == 2
    jobs[0].cancel()
    with pytest.raises(asyncio.CancelledError):
        await jobs[0]
    release.set()
    with pytest.raises(vireonix.Unavailable):
        await vireonix.analyze("next")
    with pytest.raises(vireonix.Unavailable):
        await jobs[1]
    assert len(calls) == 3


@pytest.mark.parametrize("delay,seconds", [("180", 180), ("invalid", 60), ("0", 60)])
def test_shared_backoff_and_recovery(client, clock, monkeypatch, delay, seconds):
    calls = []
    monkeypatch.setattr(settings, "vireonix_enabled", True)

    async def send(client, request, **kwargs):
        calls.append(request)
        return httpx.Response(429, request=request, headers={"Retry-After": delay})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    payload = dict(text="sample", model="vireonix:auto", vireonix_consent=True)
    for route in ["analyze", "analyze-chapter", "analyze-stream"]:
        response = client.post("/api/" + route, json=payload)
        assert "busy" in response.text
        clock[0] = seconds - 0.1
    assert len(calls) == 1
    clock[0] = seconds
    client.post("/api/analyze", json=payload)
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_cancellation_during_client_cleanup_preserves_backoff(clock, monkeypatch):
    closing = asyncio.Event()
    release = asyncio.Event()
    original = httpx.AsyncClient.__aexit__

    async def close(client, *args):
        await original(client, *args)
        closing.set()
        await release.wait()

    async def limited(client, request, **kwargs):
        return httpx.Response(429, request=request, headers={"Retry-After": "120"})

    monkeypatch.setattr(httpx.AsyncClient, "send", limited)
    monkeypatch.setattr(httpx.AsyncClient, "__aexit__", close)
    task = asyncio.create_task(vireonix.analyze("sample"))
    await asyncio.wait_for(closing.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    clock[0] = 119
    with pytest.raises(vireonix.Busy), vireonix.budget.reserve():
        pytest.fail()
    clock[0] = 120
    with vireonix.budget.reserve():
        pass


def test_http_date_and_overlapping_backoff(clock, monkeypatch):
    monkeypatch.setattr(vireonix.time, "time", lambda: 0)
    vireonix.budget.pause("Thu, 01 Jan 1970 00:03:00 GMT")
    vireonix.budget.pause("60")
    clock[0] = 179
    with pytest.raises(vireonix.Busy), vireonix.budget.reserve():
        pytest.fail()
    clock[0] = 180
    with vireonix.budget.reserve():
        pass


@pytest.mark.asyncio
async def test_long_transcript_boundary_uses_one_request_without_truncation(
    clock, monkeypatch
):
    text = "Я" * 32000
    seen = []

    async def send(client, request, **kwargs):
        import json

        seen.append(json.loads(request.content)["messages"][-1]["content"])
        return httpx.Response(503, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    with pytest.raises(vireonix.Unavailable):
        await vireonix.analyze(text)
    assert seen == [text]
    with pytest.raises(vireonix.TooLong):
        await vireonix.analyze(text + "!")
    assert seen == [text]
