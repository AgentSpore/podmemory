"""Failures nobody typed, and the places outside loguru that print visitor data."""

import os
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pymupdf
import pytest
from loguru import logger

from podmemory.api import analyze
from podmemory.services import audio_transcript
from tests.test_transcription_unavailable import URL, audio, groq, stream, upload

__all__ = ["audio", "groq"]
MARKER = "urlmarker"
SOURCE = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def logs(caplog):
    lines: list[str] = []
    sink = logger.add(lines.append, level="DEBUG")
    yield lambda: "".join(lines) + caplog.text
    logger.remove(sink)


def test_access_log_hides_the_video_id():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "podmemory.main:app", "--port", str(port)],
        env={**os.environ, "PYTHONPATH": str(SOURCE)},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert server.stdout is not None
        for line in server.stdout:
            if "Uvicorn running" in line:
                break
        # Twelve characters are refused before anything is downloaded.
        url = f"http://127.0.0.1:{port}/api/youtube-audio/idmarker1234?q={MARKER}"
        assert httpx.get(url, trust_env=False, timeout=10).status_code == 400
    finally:
        server.terminate()
        output = server.communicate(timeout=10)[0]
    assert "/api/youtube-audio/***" in output
    assert "idmarker" not in output and MARKER not in output


def test_unexpected_download_error_is_502(client, monkeypatch, logs):
    failure = AsyncMock(side_effect=ValueError(MARKER))
    monkeypatch.setattr(
        audio_transcript, "fetch_subtitles", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(audio_transcript, "download_audio", failure)
    response = client.post("/api/analyze", json={"url": URL})
    assert (response.status_code, response.json()["detail"]) == (
        502,
        "Failed to download vimeo video",
    )
    assert MARKER not in logs() and "ValueError" in logs()


@pytest.mark.parametrize("path", ["/api/analyze", "/api/analyze-stream"])
def test_unexpected_link_check_error(client, monkeypatch, logs, path):
    monkeypatch.setattr(
        analyze, "extractor_url", MagicMock(side_effect=ValueError(MARKER))
    )
    response = client.post(path, json={"url": URL})
    if path == "/api/analyze":
        assert response.status_code == 502
    else:
        assert '"stage": "error"' in response.text
    assert "Could not check this link" in response.text
    assert MARKER not in response.text + logs() and "ValueError" in logs()


@pytest.mark.parametrize(
    "name, suffix",
    [
        ("a.m4a", ".m4a"),
        ("a.urlmarker-long", ".mp3"),
        ("a.a b", ".mp3"),
        ("a", ".mp3"),
    ],
)
def test_temp_file_suffix(monkeypatch, client, groq, name, suffix):
    monkeypatch.setattr(audio_transcript.settings, "groq_api_key", "synthetic")
    groq.return_value = httpx.Response(200, json={"text": "words"})
    client.post("/api/transcribe", files={"file": (name, b"x")})
    assert Path(groq.call_args.kwargs["files"]["file"][0]).suffix == suffix


def test_unexpected_upload_error_is_502(client, monkeypatch, logs):
    monkeypatch.setattr(
        analyze, "transcribe_with_groq", AsyncMock(side_effect=OSError(MARKER))
    )
    response = upload(client)
    assert (response.status_code, response.json()["detail"]) == (
        502,
        "Transcription failed",
    )
    assert MARKER not in logs() and "OSError" in logs()


def test_rate_limit_on_both_models(client, audio, groq):
    groq.return_value = httpx.Response(429)
    assert upload(client).json() == {"detail": "GROQ_RATE_LIMIT"}
    assert groq.call_count == 2
    groq.reset_mock()
    assert stream(client)[-1]["stage"] == "groq_fallback"
    assert groq.call_count == 2
    assert isinstance(audio_transcript.asyncio.sleep, AsyncMock)
    audio_transcript.asyncio.sleep.assert_awaited()


@pytest.mark.parametrize(
    "payload", [{"text": 5}, {"text": ["words"]}, {"text": None}, {}]
)
def test_reply_without_text_is_unavailable(client, audio, groq, payload):
    groq.return_value = httpx.Response(200, json=payload)
    assert upload(client).json() == {"detail": "GROQ_UNAVAILABLE"}
    assert stream(client)[-1]["stage"] == "groq_fallback"


def test_non_ascii_key_is_unavailable(client, monkeypatch, logs):
    monkeypatch.setattr(audio_transcript.settings, "groq_api_key", "key-é-marker")
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", AsyncMock())
    response = upload(client)
    assert (response.status_code, response.json()["detail"]) == (
        503,
        "GROQ_UNAVAILABLE",
    )
    assert "marker" not in logs()


def test_broken_pdf_prints_nothing(tmp_path):
    document = pymupdf.open()
    document.new_page().insert_text((50, 50), "A sentence of study material. " * 3)
    content = document[0].get_contents()[0]
    document.update_stream(content, document.xref_stream(content) + b"\nurlmarker\n")
    document.save(tmp_path / "a.pdf")
    # MuPDF keeps the stdout it was imported with, so capfd would see nothing here.
    code = (
        "import asyncio, pathlib, sys\n"
        "from podmemory.services.text_extract import extract_from_pdf\n"
        "asyncio.run(extract_from_pdf(pathlib.Path(sys.argv[1]).read_bytes()))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "a.pdf")],
        env={**os.environ, "PYTHONPATH": str(SOURCE)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0 and "Extracted PDF" in output
    assert MARKER not in output
