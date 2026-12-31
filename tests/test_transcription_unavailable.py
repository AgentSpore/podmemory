"""Every way Groq can be unavailable ends in browser transcription."""

import json
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from podmemory.api import analyze
from podmemory.services import audio_transcript

URL = "https://vimeo.com/123456789"
BODY = "provider-body-marker"


@pytest.fixture
def audio(tmp_path, monkeypatch):
    path = tmp_path / "download" / "audio.mp3"
    path.parent.mkdir()
    path.write_bytes(b"synthetic audio")
    monkeypatch.setattr(analyze, "_temp_audio", {})
    monkeypatch.setattr(analyze, "_audio_owners", {})
    monkeypatch.setattr(analyze, "fetch_subtitles", AsyncMock(return_value=None))
    monkeypatch.setattr(analyze, "download_audio", AsyncMock(return_value=path))
    monkeypatch.setattr(audio_transcript.settings, "groq_api_key", "synthetic")
    yield path
    for audio_id in list(analyze._audio_owners):
        analyze._release_temp_audio(audio_id)


@pytest.fixture
def groq(monkeypatch):
    """Answer at the httpx boundary; no request leaves the process."""
    send = AsyncMock()
    monkeypatch.setattr(httpx.AsyncClient, "post", send)
    monkeypatch.setattr(audio_transcript.asyncio, "sleep", AsyncMock())
    return send


def stream(client):
    response = client.post("/api/analyze-stream", json={"url": URL})
    return [
        json.loads(line[5:])
        for line in response.text.splitlines()
        if line.startswith("data:")
    ]


def upload(client):
    return client.post(
        "/api/transcribe", files={"file": ("a.mp3", b"synthetic", "audio/mpeg")}
    )


OUTCOMES = {
    "http401": {"return_value": httpx.Response(401, json={"error": {"message": BODY}})},
    "http500": {"return_value": httpx.Response(500, text=BODY)},
    "connect": {"side_effect": httpx.ConnectError(BODY)},
    "timeout": {"side_effect": httpx.ReadTimeout(BODY)},
    "not-json": {"return_value": httpx.Response(200, text=BODY)},
    "not-object": {"return_value": httpx.Response(200, json=[BODY])},
    "no-key": {},
}


@pytest.fixture(params=OUTCOMES)
def unavailable(request, groq, audio, monkeypatch):
    groq.configure_mock(**OUTCOMES[request.param])
    if request.param == "no-key":
        monkeypatch.setattr(audio_transcript.settings, "groq_api_key", "")
    return request.param


def test_stream_falls_back_to_the_browser(client, unavailable, groq):
    last = stream(client)[-1]
    assert last["stage"] == "groq_fallback"
    assert client.get(last["data"]["audio_url"]).content == b"synthetic audio"
    assert BODY not in str(last)
    if unavailable == "no-key":
        groq.assert_not_called()
        assert isinstance(audio_transcript.asyncio.sleep, AsyncMock)
        audio_transcript.asyncio.sleep.assert_not_called()


def test_upload_reports_unavailable(client, unavailable):
    response = upload(client)
    assert (response.status_code, response.json()) == (
        503,
        {"detail": "GROQ_UNAVAILABLE"},
    )


def test_analyze_reports_unavailable(client, unavailable, monkeypatch, audio):
    monkeypatch.setattr(
        audio_transcript, "fetch_subtitles", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        audio_transcript, "download_audio", AsyncMock(return_value=audio)
    )
    response = client.post("/api/analyze", json={"url": URL})
    assert response.status_code == 503
    assert response.json()["detail"].startswith("GROQ_UNAVAILABLE")
    assert BODY not in response.text


@pytest.mark.parametrize("payload", [{"text": ""}, {"text": "  "}])
def test_no_speech_is_an_error_without_fallback(client, audio, groq, payload):
    groq.return_value = httpx.Response(200, json=payload)
    last = stream(client)[-1]
    assert (last["stage"], last["message"]) == (
        "error",
        "No speech was found in this audio.",
    )
    assert not analyze._temp_audio
    assert not audio.exists()


def test_unknown_error_text_is_not_shown(client, audio, monkeypatch):
    monkeypatch.setattr(
        analyze, "transcribe_with_groq", Mock(side_effect=RuntimeError(BODY))
    )
    last = stream(client)[-1]
    assert last["stage"] == "error"
    assert BODY not in last["message"]


def test_download_failure_is_502(client, monkeypatch):
    monkeypatch.setattr(
        audio_transcript, "fetch_subtitles", AsyncMock(return_value=None)
    )
    failure = audio_transcript.yt_dlp.utils.DownloadError(BODY)
    monkeypatch.setattr(
        audio_transcript, "download_audio", AsyncMock(side_effect=failure)
    )
    response = client.post("/api/analyze", json={"url": URL})
    assert (response.status_code, response.json()["detail"]) == (
        502,
        "Failed to download vimeo video",
    )
