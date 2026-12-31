"""Public YouTube analysis routes, with the network boundaries offline."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import youtube_transcript_api as youtube
from fastapi.testclient import TestClient

from podmemory.services.audio_transcript import TranscriptionUnavailable
from podmemory.services.transcript import extract_youtube_id

URL = "https://youtu.be/123456789ab?list=unused"
WATCH = "https://www.youtube.com/watch?v=123456789ab"


@pytest.fixture
def captions(monkeypatch):
    monkeypatch.setattr("podmemory.api.analyze._YT_MIN_INTERVAL", 0)
    api = MagicMock()
    api.list.side_effect = youtube.TranscriptsDisabled("123456789ab")
    monkeypatch.setattr(youtube, "YouTubeTranscriptApi", lambda **kwargs: api)
    monkeypatch.setattr(
        "podmemory.api.analyze.fetch_subtitles", AsyncMock(return_value=None)
    )
    return api.list


@pytest.fixture
def audio(monkeypatch, tmp_path):
    path = tmp_path / "sample.mp3"
    path.write_bytes(b"synthetic speech")
    download = AsyncMock(return_value=path)
    monkeypatch.setattr("podmemory.api.analyze.download_audio", download)
    return download


def test_captionless_speech_finishes(client: TestClient, captions, audio, monkeypatch):
    whisper = AsyncMock(
        return_value={"text": "Rain falls from clouds.", "language": "en"}
    )
    cards = [{"q": "Where does rain fall from?", "a": "Clouds."}]
    analyze = AsyncMock(return_value={"flashcards": cards})
    monkeypatch.setattr("podmemory.api.analyze.transcribe_with_groq", whisper)
    monkeypatch.setattr("podmemory.api.analyze.analyze_transcript", analyze)

    reply = client.post(
        "/api/analyze-stream", json={"url": URL, "model": "openrouter/free"}
    )
    events = [
        json.loads(s[5:]) for s in reply.text.splitlines() if s.startswith("data:")
    ]
    assert [e["stage"] for e in events] == [
        "fetching_subtitles",
        "downloading_audio",
        "transcribing",
        "transcription_ready",
        "analyzing",
        "done",
    ]
    assert events[-1]["data"]["flashcards"] == cards
    captions.assert_called_once_with("123456789ab")
    audio.assert_awaited_once_with(WATCH)
    assert not audio.return_value.exists()
    assert whisper.await_args is not None and analyze.await_args is not None
    assert whisper.await_args.args[0] == b"synthetic speech"
    transcript, model = analyze.await_args.args
    assert (transcript.text, transcript.source, model) == (
        "Rain falls from clouds.",
        "youtube_groq_whisper",
        "openrouter/free",
    )


def test_second_caption_source_avoids_audio(client, captions, audio, monkeypatch):
    secondary = AsyncMock(
        return_value={
            "text": "The full lesson.",
            "source": "subtitles_en",
            "language": "en",
        }
    )
    monkeypatch.setattr("podmemory.api.analyze.fetch_subtitles", secondary)
    analyze = AsyncMock(return_value={"title": "The lesson"})
    monkeypatch.setattr("podmemory.api.analyze.analyze_transcript", analyze)
    monkeypatch.setattr(
        "podmemory.api.analyze.transcribe_with_groq",
        AsyncMock(side_effect=AssertionError),
    )
    reply = client.post("/api/analyze-stream", json={"url": URL})
    assert '"stage": "done"' in reply.text
    secondary.assert_awaited_once_with(WATCH)
    audio.assert_not_called()
    assert analyze.await_args is not None
    assert analyze.await_args.args[0].text == "The full lesson."


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (youtube.VideoUnavailable("privateMarker"), 400, "unavailable or restricted"),
        (youtube.AgeRestricted("privateMarker"), 400, "unavailable or restricted"),
        (
            youtube.RequestBlocked("privateMarker"),
            502,
            "Could not retrieve YouTube subtitles",
        ),
        (RuntimeError("privateMarker"), 502, "Could not retrieve YouTube subtitles"),
    ],
)
def test_failure_never_enables_download(
    client, captions, audio, monkeypatch, error, status, message
):
    captions.side_effect = error
    secondary = AsyncMock(side_effect=AssertionError)
    monkeypatch.setattr("podmemory.api.analyze.fetch_subtitles", secondary)
    monkeypatch.setattr("podmemory.api.analyze.transcribe_url", secondary)
    plain = client.post("/api/analyze", json={"url": URL})
    stream = client.post("/api/analyze-stream", json={"url": URL})
    assert plain.status_code == status and message in plain.json()["detail"]
    assert '"stage": "error"' in stream.text and message in stream.text
    assert "privateMarker" not in plain.text + stream.text
    secondary.assert_not_called()
    audio.assert_not_called()


@pytest.mark.parametrize(
    "url", [WATCH + "x", WATCH + "&v=123456789ac", "https://youtu.be/123456789ab/extra"]
)
def test_malformed_links_do_not_fetch(client, captions, audio, url):
    response = client.post("/api/analyze", json={"url": url})
    assert response.status_code == 400
    captions.assert_not_called()
    audio.assert_not_called()


def test_non_streaming_uses_canonical_target(client, captions, monkeypatch):
    speech = AsyncMock(
        return_value={"text": "English speech", "source": "youtube_groq_whisper"}
    )
    monkeypatch.setattr("podmemory.api.analyze.transcribe_url", speech)
    cards = [{"q": "Which language?", "a": "English"}]
    result = {
        "title": "Speech",
        "tldr": "English",
        "flashcards": cards,
        "key_insights": ["English speech"],
    }
    monkeypatch.setattr(
        "podmemory.api.analyze.analyze_transcript", AsyncMock(return_value=result)
    )
    reply = client.post("/api/analyze", json={"url": URL})
    assert reply.status_code == 200 and reply.json()["flashcards"] == cards
    speech.assert_awaited_once_with(WATCH, "youtube")


def test_real_manual_track_preferred(client, captions, audio, monkeypatch):
    captions.side_effect = None
    snippet = SimpleNamespace(text="Full lesson.", start=936.5)
    manual = MagicMock(is_generated=False, language_code="en")
    manual.fetch.return_value = [snippet]
    automatic = MagicMock(is_generated=True)
    captions.return_value = [automatic, manual]
    analyze = AsyncMock(return_value={"title": "The lesson"})
    monkeypatch.setattr("podmemory.api.analyze.analyze_transcript", analyze)
    reply = client.post("/api/analyze-stream", json={"url": WATCH})
    assert '"stage": "done"' in reply.text
    automatic.fetch.assert_not_called()
    audio.assert_not_called()
    assert analyze.await_args is not None
    transcript = analyze.await_args.args[0]
    assert transcript.segments == [{"start": 936.5, "text": "Full lesson."}]
    assert (transcript.text, transcript.source) == ("Full lesson.", "youtube_manual")


def test_browser_can_claim_audio_once(client, captions, audio, monkeypatch):
    whisper = AsyncMock(side_effect=TranscriptionUnavailable("NO_GROQ_KEY"))
    monkeypatch.setattr("podmemory.api.analyze.transcribe_with_groq", whisper)
    with client:
        reply = client.post("/api/analyze-stream", json={"url": URL})
        events = [
            json.loads(s[5:]) for s in reply.text.splitlines() if s.startswith("data:")
        ]
        assert events[-1]["stage"] == "groq_fallback"
        target = events[-1]["data"]["audio_url"]
        assert client.get(target).content == b"synthetic speech"
        assert not audio.return_value.exists()
        assert client.get(target).status_code == 404


@pytest.mark.parametrize(
    "url",
    [
        "https://example.test/watch?v=123456789ab",
        "https://example.test/shorts/123456789ab",
        "https://youtu.be.example.test/123456789ab",
    ],
)
def test_unrelated_hosts_never_become_youtube_downloads(url):
    assert extract_youtube_id(url) is None


@pytest.mark.parametrize("route", ["analyze", "analyze-stream"])
def test_unreadable_track_never_sends_audio(
    route, client, captions, audio, monkeypatch
):
    from podmemory.services import audio_transcript as media

    downloader = MagicMock()
    downloader.return_value.__enter__.return_value.extract_info.return_value = {
        "subtitles": {"en": [{"ext": "vtt", "url": "https://example.org/en.vtt"}]}
    }
    monkeypatch.setattr(media.yt_dlp, "YoutubeDL", downloader)
    monkeypatch.setattr(
        media, "fetch_response", lambda *a, **kw: SimpleNamespace(status=403)
    )
    monkeypatch.setattr(media, "download_audio", audio)
    monkeypatch.setattr("podmemory.api.analyze.fetch_subtitles", media.fetch_subtitles)
    response = client.post(f"/api/{route}", json={"url": URL})
    audio.assert_not_awaited()
    downloader.assert_called_once()
    if route == "analyze":
        assert response.status_code == 502
    else:
        assert "Could not verify YouTube subtitles" in response.text


@pytest.mark.asyncio
async def test_live_chat_is_not_a_speech_track(monkeypatch):
    from podmemory.services import audio_transcript as media

    downloader = MagicMock()
    downloader.return_value.__enter__.return_value.extract_info.return_value = {
        "subtitles": {"live_chat": [{"ext": "json", "url": "https://example.org/chat"}]}
    }
    monkeypatch.setattr(media.yt_dlp, "YoutubeDL", downloader)
    assert await media.fetch_subtitles(WATCH) is None
