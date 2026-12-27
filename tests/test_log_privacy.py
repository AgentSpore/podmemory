"""What visitors submit stays out of loguru, stdlib logging and stderr."""

import logging
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from loguru import logger

from podmemory.services import audio_transcript, text_extract, transcript

URL = "https://vimeo.com/123456789?ref=urlmarker"
PAGE = "https://example.com/urlmarker"
YOUTUBE = "https://www.youtube.com/watch?v=idmarker123"
MARKERS = ("urlmarker", "idmarker123", "titlemarker", "authormarker", "filemarker", "bodymarker")
ARTICLE = (
    "<html><head><title>titlemarker</title><meta name='author' content='authormarker'></head>"
    "<body><article>" + "<p>A sentence of study material for the reader.</p>" * 20
    + "</article></body></html>"
)


@pytest.fixture
def output(capfd, caplog):
    lines: list[str] = []
    sink = logger.add(lines.append, level="DEBUG")

    def read() -> str:
        captured = capfd.readouterr()
        return "".join(lines) + captured.out + captured.err + caplog.text

    yield read
    logger.remove(sink)


def assert_clean(text: str) -> None:
    assert not [marker for marker in MARKERS if marker in text]


@pytest.fixture
def failing_ytdlp(monkeypatch):
    """The real YoutubeDL reports the error, as it does for a broken link."""

    def extract_info(self, url, download=True):
        self.report_warning(f"slow server for {url} titlemarker")
        self.report_error(f"cannot download {url} titlemarker")

    monkeypatch.setattr(audio_transcript.yt_dlp.YoutubeDL, "extract_info", extract_info)


@pytest.mark.parametrize("path", ["/api/analyze", "/api/analyze-stream"])
def test_failed_platform_download(client, output, failing_ytdlp, path):
    client.post(path, json={"url": URL})
    assert_clean(output())


def test_failed_youtube_download_and_subtitles(client, output, failing_ytdlp, monkeypatch):
    api = MagicMock()
    api.return_value.list.side_effect = Exception("bodymarker idmarker123")
    monkeypatch.setattr("youtube_transcript_api.YouTubeTranscriptApi", api)
    client.get("/api/youtube-audio/idmarker123")
    client.post("/api/analyze", json={"url": YOUTUBE})
    assert_clean(output())


@pytest.mark.asyncio
async def test_youtube_error_text_is_not_returned(monkeypatch):
    api = MagicMock()
    api.return_value.list.side_effect = Exception("bodymarker")
    monkeypatch.setattr("youtube_transcript_api.YouTubeTranscriptApi", api)
    with pytest.raises(ValueError) as caught:
        await transcript.get_youtube_transcript(YOUTUBE)
    assert_clean(str(caught.value))


@pytest.mark.parametrize("path", ["/api/analyze", "/api/analyze-stream"])
@pytest.mark.parametrize("page", [ARTICLE, None])
def test_article(client, output, monkeypatch, path, page):
    def fetch(url):
        if page is None:
            logging.getLogger("trafilatura.downloads").error("download error: %s", url)
            logging.getLogger("urllib3.connectionpool").warning("Retrying: %s", url)
        return page

    monkeypatch.setattr(text_extract.trafilatura, "fetch_url", fetch)
    client.post(path, json={"url": PAGE})
    assert_clean(output())


@pytest.mark.parametrize("path", ["/api/analyze", "/api/analyze-stream"])
def test_unexpected_article_error(client, output, monkeypatch, path):
    failure = OSError(f"bodymarker {PAGE}")
    monkeypatch.setattr(text_extract.trafilatura, "fetch_url", MagicMock(side_effect=failure))
    client.post(path, json={"url": PAGE})
    assert_clean(output())


def test_successful_pdf(client, output, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    document = pymupdf.open()
    document.new_page().insert_text((50, 50), "A sentence of study material. " * 3)
    response = client.post(
        "/api/extract-pdf", files={"file": ("filemarker.pdf", document.tobytes())}
    )
    assert response.status_code == 200
    assert_clean(output())


@pytest.mark.parametrize("kind", ["pdf", "epub"])
def test_unexpected_file_error(client, output, monkeypatch, kind):
    failure = AsyncMock(side_effect=OSError("bodymarker filemarker"))
    monkeypatch.setattr(f"podmemory.api.analyze.extract_from_{kind}", failure)
    client.post(f"/api/extract-{kind}", files={"file": (f"filemarker.{kind}", b"x")})
    assert_clean(output())


def test_epub_parser_text_is_not_returned(client, output, monkeypatch):
    failure = MagicMock(side_effect=ValueError("bodymarker"))
    monkeypatch.setattr(text_extract, "_read_epub_with_fallbacks", failure)
    response = client.post("/api/extract-epub", files={"file": ("filemarker.epub", b"x")})
    assert response.status_code == 400
    assert_clean(response.text + output())


def test_successful_epub(client, output, monkeypatch):
    item = MagicMock(media_type="application/xhtml+xml")
    item.get_id.return_value = "one"
    item.get_content.return_value = ARTICLE.encode()
    book = MagicMock(spine=[("one", "yes")])
    book.get_items.return_value = [item]
    book.get_metadata.side_effect = lambda _, name: [(f"{name}: titlemarker authormarker", {})]
    monkeypatch.setattr(text_extract, "_read_epub_with_fallbacks", lambda _: (book, {}))
    response = client.post("/api/extract-epub", files={"file": ("filemarker.epub", b"x")})
    assert response.status_code == 200
    assert_clean(output())


def test_refused_transcription_body(client, output, monkeypatch):
    monkeypatch.setattr(audio_transcript.settings, "groq_api_key", "synthetic")
    answer = httpx.Response(400, json={"error": {"message": "bodymarker"}})
    monkeypatch.setattr(httpx.AsyncClient, "post", AsyncMock(return_value=answer))
    response = client.post("/api/transcribe", files={"file": ("filemarker.mp3", b"x")})
    assert_clean(response.text + output())
