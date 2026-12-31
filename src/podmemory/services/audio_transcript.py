"""Audio transcription: subtitles → Groq Whisper → browser Whisper fallback.

Pipeline for non-YouTube platforms:
1. fetch_subtitles() — yt-dlp metadata only, no download (~1-2s)
2. transcribe_with_groq() — yt-dlp audio + Groq Whisper API (~30-90s)
3. Browser Whisper.js — frontend fallback when Groq unavailable
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import tempfile
from copy import deepcopy
from pathlib import Path

import httpx
import yt_dlp
from loguru import logger
from trafilatura.downloads import fetch_response
from trafilatura.settings import DEFAULT_CONFIG
from yt_dlp.extractor import gen_extractor_classes

from ..core.config import settings
from .transcript import detect_platform
from .url_guard import AUDIO_FETCHES, FetchBusy, run_fetch

MEDIA_ERRORS = (
    FetchBusy,
    yt_dlp.utils.YoutubeDLError,
    OSError,
    ValueError,
    RuntimeError,
    KeyError,
    TypeError,
)

_WHISPER_MODELS = ["whisper-large-v3-turbo", "whisper-large-v3"]

# Only dedicated platform extractors are used.
_EXTRACTORS = ["default", "-generic"]
# trafilatura checks the peer address on every hop and caps the decoded size.
# Here a certificate error fails the request.
_FETCH_CONFIG = deepcopy(DEFAULT_CONFIG)
_FETCH_CONFIG.set("DEFAULT", "INSECURE_SSL_FALLBACK", "off")
_SUBTITLES_TIMEOUT = 60
# Covers the download of 15 minutes of audio and its conversion.
_DOWNLOAD_TIMEOUT = 600
# Seconds ffmpeg waits for data from a media server; socket_timeout does not reach it.
_MEDIA_IO_TIMEOUT = 30
# Mobile and preview addresses of pages that a dedicated extractor reads.
_REWRITES = (
    ("//m.rutube.ru/", "//rutube.ru/"),
    ("//m.bilibili.com/", "//www.bilibili.com/"),
    ("//t.me/s/", "//t.me/"),
)


class TranscriptionUnavailable(RuntimeError):
    """Server transcription cannot be used; the reason is safe to log and return."""


class NoSpeechDetected(RuntimeError):
    """The provider answered, but heard no words."""


class _SilentLog:
    """yt-dlp prints errors to stderr even with `quiet`, and they name the video."""

    def debug(self, message: str) -> None:
        pass

    info = warning = error = debug


def _has_extractor(url: str) -> bool:
    return any(
        ie.ie_key() != "Generic" and ie.suitable(url) for ie in gen_extractor_classes()
    )


def extractor_url(url: str) -> str | None:
    """The URL a dedicated yt-dlp extractor reads, following a share link once.

    The caller must check the result: a redirect may lead anywhere public.
    """
    for old, new in _REWRITES:
        url = url.replace(old, new, 1)
    if _has_extractor(url):
        return url
    response = fetch_response(url, config=_FETCH_CONFIG)
    if response and _has_extractor(response.url):
        return response.url
    return None


# SRT/VTT noise: timestamps, sequence numbers, headers, HTML tags
_SUB_TIMESTAMP_RE = re.compile(r"\d{2}:\d{2}[:\.,]\d{2,3}\s*-->.*")
_SUB_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SUB_HEADERS = {"WEBVTT", "NOTE", "STYLE", "Kind:", "Language:"}


def _parse_subtitle_text(raw: str) -> str:
    """Parse SRT/VTT content into plain text."""
    lines: list[str] = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line or line.isdigit():
            continue
        if _SUB_TIMESTAMP_RE.match(line):
            continue
        if any(line.startswith(h) for h in _SUB_HEADERS):
            continue
        line = _SUB_HTML_TAG_RE.sub("", line)
        if line:
            lines.append(line)
    return " ".join(lines)


def _read_subtitle(url: str) -> str | None:
    """Text of the subtitle file at a URL, or None when it cannot be used."""
    response = fetch_response(url, decode=True, config=_FETCH_CONFIG)
    if (
        not response
        or response.status != 200
        or not response.html
        or len(response.html) < 50
    ):
        return None
    text = _parse_subtitle_text(response.html)
    return text if len(text) >= 20 else None


def _read_speech_tracks(url: str, tracks: dict) -> dict | None:
    subs = {lang: formats for lang, formats in tracks.items() if lang != "live_chat"}
    if not subs:
        return None

    for lang, formats in subs.items():
        sub_url = next((f["url"] for f in formats if f["ext"] in ("srt", "vtt")), None)
        if not sub_url:
            continue

        text = _read_subtitle(sub_url)
        if not text:
            continue

        return {"text": text, "source": f"subtitles_{lang}", "language": lang}

    if detect_platform(url) == "youtube":
        raise RuntimeError("Advertised subtitles could not be read")
    return None


async def fetch_subtitles(url: str) -> dict | None:
    """Extract subtitles via yt-dlp metadata (no audio download).

    Returns {text, source, language} or None if unavailable.
    """

    def _fetch() -> dict | None:
        options = {
            "quiet": True,
            "skip_download": True,
            "writesubtitles": True,
            "allowed_extractors": _EXTRACTORS,
        }
        options["logger"] = _SilentLog()
        with yt_dlp.YoutubeDL(options) as ydl:
            info = ydl.extract_info(url, download=False)

        return _read_speech_tracks(url, info.get("subtitles") or {})

    return await run_fetch(_fetch, timeout=_SUBTITLES_TIMEOUT)


def _read_transcription(resp: httpx.Response, model: str) -> dict:
    # The body is never quoted: a provider error may repeat what was sent.
    if resp.status_code != 200:
        raise TranscriptionUnavailable(f"HTTP {resp.status_code}")
    try:
        data = resp.json()
    except ValueError:
        raise TranscriptionUnavailable("invalid JSON") from None
    if not isinstance(data, dict):
        raise TranscriptionUnavailable("invalid JSON")
    text = data.get("text")
    if not isinstance(text, str):
        raise TranscriptionUnavailable("no text in the reply")
    if not text.strip():
        raise NoSpeechDetected("Empty transcription")

    logger.info("Transcribed with {} ({} chars)", model, len(text))
    return {
        "text": text,
        "source": "groq_whisper",
        "language": data.get("language", "unknown"),
    }


async def transcribe_with_groq(audio_data: bytes, filename: str = "audio.mp3") -> dict:
    """Transcribe via Groq Whisper API. Cascades: turbo → v3 on 403/429/503."""
    if not settings.groq_api_key:
        raise TranscriptionUnavailable("NO_GROQ_KEY")

    # The name is the visitor's: only a plain extension reaches the temporary file.
    suffix = Path(filename).suffix
    if not re.fullmatch(r"\.[A-Za-z0-9]{1,8}", suffix):
        suffix = ".mp3"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    tmp = Path(tmp_path)
    try:
        os.write(fd, audio_data)
        os.close(fd)

        for model in _WHISPER_MODELS:
            async with httpx.AsyncClient(timeout=120) as client:
                with open(tmp, "rb") as f:
                    resp = await client.post(
                        "https://api.groq.com/openai/v1/audio/transcriptions",
                        headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                        files={"file": (tmp.name, f, "audio/mpeg")},
                        data={"model": model, "response_format": "verbose_json"},
                    )

            if resp.status_code in (403, 429, 503):
                logger.warning(
                    "Groq {} returned {} — trying next model", model, resp.status_code
                )
                await asyncio.sleep(3)
                continue

            return _read_transcription(resp, model)

        raise TranscriptionUnavailable("GROQ_RATE_LIMIT")
    except (httpx.HTTPError, UnicodeError) as error:
        # The type only: the message can quote the Authorization header.
        raise TranscriptionUnavailable(type(error).__name__) from None
    finally:
        tmp.unlink(missing_ok=True)


def _remove_download(path: Path) -> None:
    """Delete a downloaded file and its temporary directory."""
    shutil.rmtree(path.parent, ignore_errors=True)


async def download_audio(url: str) -> Path:
    """Download audio via yt-dlp + ffmpeg extraction (mp3 64kbps)."""

    def _download() -> Path:
        tmp_dir = tempfile.mkdtemp(prefix="podmemory_")
        output_path = str(Path(tmp_dir) / "audio.%(ext)s")

        ydl_opts = {
            "allowed_extractors": _EXTRACTORS,
            "format": "bestaudio[ext=m4a]/bestaudio/worst",
            "outtmpl": output_path,
            "quiet": True,
            "no_warnings": True,
            "logger": _SilentLog(),
            "extract_flat": False,
            "socket_timeout": 30,
            # ffmpeg counts in microseconds.
            "external_downloader_args": {
                "ffmpeg_i": ["-rw_timeout", str(_MEDIA_IO_TIMEOUT * 1_000_000)]
            },
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "64",
                }
            ],
            "download_ranges": yt_dlp.utils.download_range_func(None, [(0, 900)]),
            "force_keyframes_at_cuts": True,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                for f in Path(tmp_dir).iterdir():
                    if f.is_file() and f.suffix in (
                        ".mp3",
                        ".m4a",
                        ".ogg",
                        ".opus",
                        ".wav",
                    ):
                        return f
                prepared = Path(ydl.prepare_filename(info))
                for candidate in (prepared, prepared.with_suffix(".mp3")):
                    if candidate.exists():
                        return candidate
                raise RuntimeError("Download completed but audio file not found")
        except BaseException:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    return await run_fetch(
        _download,
        timeout=_DOWNLOAD_TIMEOUT,
        discard=_remove_download,
        pool=AUDIO_FETCHES,
    )


async def download_youtube_audio(video_id: str) -> Path:
    """Download audio from YouTube (convenience wrapper)."""
    return await download_audio(f"https://www.youtube.com/watch?v={video_id}")


async def transcribe_url(url: str, platform: str = "unknown") -> dict:
    """Subtitles (fast) → yt-dlp + Groq Whisper (fallback).

    Returns {text, source, language} or raises RuntimeError.
    """
    try:
        subs = await fetch_subtitles(url)
        if subs:
            logger.info("Got subtitles for {} ({} chars)", platform, len(subs["text"]))
            return subs
    except Exception as e:
        logger.debug("Subtitle fetch failed for {}: {}", platform, type(e).__name__)
        if platform == "youtube" or isinstance(e, FetchBusy):
            raise

    logger.info("No subtitles, downloading audio from {}", platform)
    audio_path = await download_audio(url)

    try:
        with audio_path.open("rb") as stream:
            audio_data = stream.read(25 * 1024 * 1024 + 1)
        size_mb = len(audio_data) / (1024 * 1024)
        logger.info("Downloaded {:.1f} MB, transcribing with Groq...", size_mb)

        if size_mb > 25:
            raise RuntimeError("Audio too large (>25MB). Try a shorter video.")

        result = await transcribe_with_groq(audio_data, f"{platform}_audio.m4a")
        result["source"] = f"{platform}_groq_whisper"
        return result
    finally:
        _remove_download(audio_path)
