import asyncio
import json as json_lib
import random
import re
import tempfile
import time
import uuid
from contextlib import aclosing
from pathlib import Path
from dataclasses import dataclass
from typing import AsyncGenerator

import genanki
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, Response
from loguru import logger
from sse_starlette.sse import EventSourceResponse
from starlette.types import Receive, Scope, Send

from ..core.config import settings
from ..schemas.analysis import (
    PUBLIC_CHOICE,
    VIREONIX_CHOICE,
    AnalyzeRequest,
    AnalysisResponse,
    AnkiExportRequest,
)
from ..services.analyzer import (
    GROQ_CHOICE,
    analyze_transcript,
    AnalysisError,
    ProviderAccessError,
)
from ..services.model_catalog import fetch_free_models, preselected_model
from ..services.transcript import (
    detect_platform,
    extract_youtube_id,
    MissingCaptions,
    RestrictedVideo,
    get_youtube_transcript,
    from_user_paste,
    Transcript,
)
from ..services.audio_transcript import (
    download_audio,
    fetch_subtitles,
    transcribe_with_groq,
    download_youtube_audio,
    transcribe_url,
    extractor_url,
)
from ..services.audio_transcript import (
    MEDIA_ERRORS,
    NoSpeechDetected,
    TranscriptionUnavailable,
)
from ..services.text_extract import (
    extract_from_url,
    extract_from_pdf,
    extract_from_epub,
)
from ..services.url_guard import (
    FetchBusy,
    UnsafeURL,
    UnsupportedLink,
    check_url,
    run_fetch,
)

router = APIRouter(prefix="/api", tags=["analysis"])

_LINK_TIMEOUT = 30
_LINK_CHECK_FAILED = "Could not check this link. Please try again."
_yt_lock = asyncio.Lock()
_yt_last_request: float = 0
_YT_MIN_INTERVAL = 5

# YouTube video ID: exactly 11 chars, alphanumeric + dash + underscore
_YT_VIDEO_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{11}$")

# Temp audio files for browser Whisper fallback (when Groq is unavailable)
_TEMP_AUDIO_TTL = (
    300  # Browser fetches immediately; abandoned offers expire in five minutes.
)
_TEMP_AUDIO_MAX_FILES = 8
_TEMP_AUDIO_MAX_BYTES = 50 * 1024 * 1024
_MAX_TRANSCRIPTION_BYTES = 25 * 1024 * 1024


@dataclass
class _AudioOwner:
    path: Path
    size: int
    retry: asyncio.TimerHandle | None = None


# Pending links own an expiry timer; a GET consumes only this one-shot eligibility.
_temp_audio: dict[str, tuple[Path, asyncio.TimerHandle]] = {}
# Count and bytes include pending AND claimed/streaming files until removal succeeds.
_audio_owners: dict[str, _AudioOwner] = {}


def _remove_audio_file(path: Path) -> bool:
    """Return whether the audio was removed; an empty-directory failure is harmless."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return False
    try:
        path.parent.rmdir()
    except OSError:
        pass
    return True


def _release_temp_audio(audio_id: str) -> None:
    pending = _temp_audio.pop(audio_id, None)
    if pending is not None:
        pending[1].cancel()
    owner = _audio_owners.get(audio_id)
    if owner is None:
        return
    if owner.retry is not None:
        owner.retry.cancel()
    if _remove_audio_file(owner.path):
        _audio_owners.pop(audio_id)
    else:
        # Keep failed deletions charged to the budget; never expose paths/tokens.
        logger.warning("Temporary audio cleanup failed; capacity remains reserved")
        owner.retry = asyncio.get_running_loop().call_later(
            1, _release_temp_audio, audio_id
        )


def _expire_temp_audio(audio_id: str) -> None:
    if audio_id in _temp_audio:
        _release_temp_audio(audio_id)


def _offer_temp_audio(path: Path) -> str | None:
    size = path.stat().st_size
    if (
        len(_audio_owners) >= _TEMP_AUDIO_MAX_FILES
        or sum(owner.size for owner in _audio_owners.values()) + size
        > _TEMP_AUDIO_MAX_BYTES
    ):
        return None
    # No await between admission and registration: concurrent requests cannot overbook.
    audio_id = uuid.uuid4().hex[:12]
    timer = asyncio.get_running_loop().call_later(
        _TEMP_AUDIO_TTL, _expire_temp_audio, audio_id
    )
    _audio_owners[audio_id] = _AudioOwner(path, size)
    _temp_audio[audio_id] = (path, timer)
    return audio_id


class _TemporaryAudioResponse(FileResponse):
    """Keep capacity reserved through sending, including cancellation/range errors."""

    def __init__(self, path: Path, audio_id: str):
        super().__init__(path, media_type="audio/mpeg", filename="audio.mp3")
        self.audio_id = audio_id

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            _release_temp_audio(self.audio_id)


async def _router_models(extra: bool) -> tuple[list[dict], str]:
    """Keep operator defaults separate from providers that require explicit selection."""
    reserved = {PUBLIC_CHOICE, GROQ_CHOICE, VIREONIX_CHOICE}
    models = []
    if not extra or settings.openrouter_api_key:
        models = [m for m in await fetch_free_models() if m["id"] not in reserved]
    default = preselected_model(models, settings.llm_model, reserved)
    if not models and default and settings.openrouter_api_key:
        models.append({"id": default, "name": f"OpenRouter · {default}"})
    return models, default


@router.get("/config")
async def get_config():
    if settings.apiaifree_only:
        return {
            "default_model": "",
            "models": [
                {"id": "", "name": "Choose a model"},
                {"id": PUBLIC_CHOICE, "name": "API AI Free"},
            ],
            "has_api_key": False,
        }
    groq = settings.groq_analysis_available
    extra = groq or settings.vireonix_enabled
    models, default = await _router_models(extra)
    if extra and not models:
        # Browsers select the first option even without a selected attribute.
        default = ""
        models.append({"id": "", "name": "Choose a model"})
    if settings.vireonix_enabled:
        models.append({"id": VIREONIX_CHOICE, "name": "Vireonix Auto"})
    if groq:
        models.append({"id": GROQ_CHOICE, "name": "Groq · GPT-OSS 20B (short texts)"})
    return {
        "default_model": default,
        "models": models,
        "has_api_key": bool(settings.openrouter_api_key),
    }


@router.get("/temp-audio/{audio_id}")
async def get_temp_audio(audio_id: str):
    """Serve temp audio file for browser Whisper fallback."""
    pending = _temp_audio.pop(audio_id, None)
    if pending is None:
        raise HTTPException(404, "Audio not found or already downloaded")
    path, timer = pending
    timer.cancel()
    if not path.is_file():
        _release_temp_audio(audio_id)
        raise HTTPException(404, "Audio not found or already downloaded")
    return _TemporaryAudioResponse(path, audio_id)


@router.get("/youtube-audio/{video_id}")
async def get_youtube_audio(video_id: str):
    """Download audio from YouTube via yt-dlp."""
    if not _YT_VIDEO_ID_RE.match(video_id):
        raise HTTPException(400, "Invalid video ID")
    try:
        audio_path = await download_youtube_audio(video_id)
        return FileResponse(
            audio_path, media_type="audio/mp4", filename=f"{video_id}.m4a"
        )
    except FetchBusy as e:
        raise HTTPException(503, str(e))
    except Exception as e:
        logger.error("YouTube audio download failed: {}", type(e).__name__)
        raise HTTPException(502, "Failed to download audio")


@router.post("/extract-pdf")
async def extract_pdf(file: UploadFile = File(...)):
    """Extract text from PDF. Returns {text, title, word_count, chapters}."""
    if file.size and file.size > 50 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 50MB)")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > 50 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 50MB)")
    try:
        extracted = await extract_from_pdf(data, file.filename or "document.pdf")
        return {
            "text": extracted.text,
            "title": extracted.title,
            "word_count": extracted.word_count,
            "chapters": len(extracted.chapters),
            "source_type": "pdf",
        }
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.error("PDF extraction failed: {}", type(e).__name__)
        raise HTTPException(502, "Failed to extract PDF text")


@router.post("/extract-epub")
async def extract_epub_file(file: UploadFile = File(...)):
    """Extract text from EPUB with chapter structure.

    Returns {text, title, author, word_count, chapters: [{title, text, word_count}]}.
    """
    if file.size and file.size > 100 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 100MB)")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > 100 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 100MB)")
    try:
        extracted = await extract_from_epub(data, file.filename or "book.epub")
        return {
            "text": extracted.text,
            "title": extracted.title,
            "author": extracted.author,
            "word_count": extracted.word_count,
            "source_type": "book",
            "chapters": [
                {
                    "title": ch["title"],
                    "text": ch["text"],
                    "word_count": len(ch["text"].split()),
                }
                for ch in extracted.chapters
            ],
        }
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.error("EPUB extraction failed: {}", type(e).__name__)
        raise HTTPException(502, "Failed to extract EPUB text")


@router.post("/analyze-chapter", response_model=AnalysisResponse)
async def analyze_chapter(req: AnalyzeRequest):
    """Analyze a single book chapter. Send text + source_type='book'."""
    if not req.text:
        raise HTTPException(400, "Provide chapter text")
    transcript = from_user_paste(req.text)
    transcript.source = "book_chapter"
    try:
        result = await analyze_transcript(
            transcript, req.model, source_type=req.source_type or "book"
        )
    except AnalysisError as e:
        logger.error("Chapter analysis failed: {}", e)
        raise HTTPException(502, e.public_message)
    return AnalysisResponse(**result)


@router.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """Transcribe uploaded audio/video via Groq Whisper. Returns {text, source}."""
    if file.size and file.size > 25 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 25MB)")
    data = await file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 25MB)")
    try:
        result = await transcribe_with_groq(data, file.filename or "audio.mp3")
        return {"text": result["text"], "source": result["source"]}
    except TranscriptionUnavailable as e:
        logger.warning("Server transcription unavailable: {}", e)
        code = "GROQ_RATE_LIMIT" if str(e) == "GROQ_RATE_LIMIT" else "GROQ_UNAVAILABLE"
        raise HTTPException(503, code)
    except Exception as e:  # noqa: BLE001 - the text may quote the visitor's URL or file
        logger.error("Transcription failed: {}", type(e).__name__)
        raise HTTPException(502, "Transcription failed")


async def _check_request_url(req: AnalyzeRequest) -> None:
    """Refuse a non-public address before any handler code fetches it."""
    if not req.url:
        return
    platform = detect_platform(req.url)
    req.url = await check_url(req.url, platform)
    if platform == "youtube":
        video_id = extract_youtube_id(req.url)
        if not video_id:
            raise UnsupportedLink
        req.url = await check_url(
            f"https://www.youtube.com/watch?v={video_id}", platform
        )
    elif platform:
        target = await run_fetch(extractor_url, req.url, timeout=_LINK_TIMEOUT)
        if target is None:
            raise UnsupportedLink
        req.url = await check_url(target, platform)


async def _checked_request(req: AnalyzeRequest) -> AnalyzeRequest:
    if settings.apiaifree_only != (req.model == PUBLIC_CHOICE):
        raise HTTPException(400, "Choose an available analysis provider.")
    try:
        await _check_request_url(req)
    except UnsafeURL as e:
        raise HTTPException(400, str(e))
    except FetchBusy as e:
        raise HTTPException(503, str(e))
    except Exception as e:  # noqa: BLE001 - the text may quote the visitor's URL or file
        logger.error("Link check failed: {}", type(e).__name__)
        raise HTTPException(502, _LINK_CHECK_FAILED)
    return req


async def _platform_transcript(url: str, platform: str) -> Transcript:
    try:
        result = await transcribe_url(url, platform)
    except FetchBusy as e:
        raise HTTPException(503, str(e))
    except TranscriptionUnavailable as e:
        logger.warning("Server transcription unavailable for {}: {}", platform, e)
        raise HTTPException(503, f"GROQ_UNAVAILABLE: {e}")
    except RuntimeError as e:
        logger.error("Transcription failed for {}: {}", platform, type(e).__name__)
        raise HTTPException(502, f"Failed to transcribe {platform} video")
    except Exception as e:  # noqa: BLE001 - the text may quote the visitor's URL or file
        logger.error("Download failed for {}: {}", platform, type(e).__name__)
        raise HTTPException(502, _download_failure(e, platform))
    transcript = from_user_paste(result["text"], result.get("language", "unknown"))
    transcript.source = result["source"]
    return transcript


def _download_failure(error: Exception, platform: str) -> str:
    if isinstance(error, FetchBusy):
        return str(error)
    if platform == "youtube":
        return "NO_SUBTITLES: Audio could not be downloaded. Upload an authorized audio or video file."
    return f"Failed to download {platform} video"


async def _youtube_captions(url: str) -> Transcript | None:
    global _yt_last_request
    async with _yt_lock:
        wait = _YT_MIN_INTERVAL - (time.monotonic() - _yt_last_request)
        if wait > 0:
            await asyncio.sleep(wait)
        _yt_last_request = time.monotonic()
    try:
        return await get_youtube_transcript(url)
    except MissingCaptions:
        return None
    except FetchBusy as error:
        raise HTTPException(503, str(error)) from None
    except RestrictedVideo:
        raise HTTPException(400, "This video is unavailable or restricted.") from None
    except ValueError:
        raise HTTPException(
            502,
            "Could not retrieve YouTube subtitles. Try again or upload an authorized file.",
        ) from None


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_video(req: AnalyzeRequest = Depends(_checked_request)):
    if not req.url and not req.text:
        raise HTTPException(400, "Provide a video URL or transcript text")

    transcript = None
    source_type = req.source_type or ""
    platform = detect_platform(req.url) if req.url else None

    if req.url and platform == "youtube":
        transcript = await _youtube_captions(req.url)
        if transcript is None:
            transcript = await _platform_transcript(req.url, platform)

    elif req.url and platform:
        transcript = await _platform_transcript(req.url, platform)

    elif req.url and not platform:
        # Not a video platform — try as article URL
        try:
            extracted = await extract_from_url(req.url)
            transcript = from_user_paste(extracted.text, extracted.language)
            transcript.source = f"article:{req.url}"
            source_type = "article"
        except ValueError as e:
            raise HTTPException(400, str(e))
        except FetchBusy as e:
            raise HTTPException(503, str(e))
        except Exception as e:
            logger.error("Article extraction failed: {}", type(e).__name__)
            raise HTTPException(502, "Failed to extract article text")

    elif req.text:
        transcript = from_user_paste(req.text)
    else:
        raise HTTPException(400, "No input provided")

    if not transcript:
        raise HTTPException(502, "Failed to obtain transcript")

    try:
        result = await analyze_transcript(
            transcript, req.model, source_type=source_type
        )
    except AnalysisError as e:
        logger.error("Analysis failed: {}", e)
        raise HTTPException(502, e.public_message)

    return AnalysisResponse(**result)


def _browser_handoff(audio_path: Path) -> tuple[bool, str]:
    """Offer the audio for browser transcription: (ownership moved, event to send)."""
    audio_id = _offer_temp_audio(audio_path)
    if audio_id is None:
        # Refusal must not retain bytes while a slow client holds this yield.
        _remove_audio_file(audio_path)
        return False, _sse_event(
            "error", 0, "Browser transcription is busy. Please try again shortly."
        )
    return True, _sse_event(
        "groq_fallback",
        45,
        "Server transcription unavailable. Switching to browser...",
        {"audio_url": f"/api/temp-audio/{audio_id}"},
    )


def _sse_event(
    stage: str, progress: int, message: str, data: dict | None = None
) -> str:
    payload = {"stage": stage, "progress": progress, "message": message}
    if data:
        payload["data"] = data
    return json_lib.dumps(payload, ensure_ascii=False)


async def _guarded_events(
    req: AnalyzeRequest, events: AsyncGenerator[str, None]
) -> AsyncGenerator[str, None]:
    """The stream reports a refused address as an error event, which the frontend reads."""
    if settings.apiaifree_only != (req.model == PUBLIC_CHOICE):
        yield _sse_event("error", 0, "Choose an available analysis provider.")
        return
    checked = False
    try:
        try:
            await _check_request_url(req)
        except (UnsafeURL, FetchBusy) as exc:
            yield _sse_event("error", 0, str(exc))
            return
        checked = True
        # Closing the response must close the inner generator too: it owns the temp audio.
        async with aclosing(events):
            async for event in events:
                yield event
    except Exception as e:  # noqa: BLE001 - the text may quote the visitor's URL or file
        logger.error(
            "{} failed: {}", "Stream" if checked else "Link check", type(e).__name__
        )
        yield _sse_event(
            "error", 0, "Internal error" if checked else _LINK_CHECK_FAILED
        )


async def _stream_captions(url: str, platform: str) -> Transcript | None:
    # Try subtitles first (instant, ~1-2s)
    if platform == "youtube":
        transcript = await _youtube_captions(url)
        if transcript is not None:
            return transcript
    try:
        subs = await fetch_subtitles(url)
    except FetchBusy as exc:
        raise HTTPException(503, str(exc)) from None
    except MEDIA_ERRORS as exc:
        logger.debug("Subtitle fetch failed: {}", type(exc).__name__)
        if platform == "youtube":
            raise HTTPException(
                502, "Could not verify YouTube subtitles. Try again later."
            ) from None
        return None
    if not subs:
        return None
    transcript = from_user_paste(subs["text"], subs.get("language", "unknown"))
    transcript.source = subs["source"]
    return transcript


async def _speech(path: Path, platform: str) -> Transcript:
    with path.open("rb") as stream:
        data = stream.read(_MAX_TRANSCRIPTION_BYTES + 1)
    if len(data) > _MAX_TRANSCRIPTION_BYTES:
        raise HTTPException(413, "Audio too large (>25MB). Try a shorter video.")
    result = await transcribe_with_groq(data, f"{platform}_audio.m4a")
    transcript = from_user_paste(result["text"], result.get("language", "unknown"))
    transcript.source = f"{platform}_groq_whisper"
    return transcript


async def _audio_events(
    url: str, platform: str
) -> AsyncGenerator[str | Transcript, None]:
    yield _sse_event(
        "downloading_audio",
        15,
        f"No subtitles. Downloading up to 15 minutes of audio from {platform}...",
    )
    try:
        path = await download_audio(url)
    except MEDIA_ERRORS as exc:
        logger.error("Download failed for {}: {}", platform, type(exc).__name__)
        yield _sse_event("error", 0, _download_failure(exc, platform))
        return
    transferred = False
    try:
        yield _sse_event("transcribing", 40, "Transcribing audio with Whisper...")
        transcript = await _speech(path, platform)
    except TranscriptionUnavailable as exc:
        logger.warning("Server transcription unavailable for {}: {}", platform, exc)
        transferred, event = _browser_handoff(path)
        yield event
        return
    except NoSpeechDetected:
        yield _sse_event("error", 0, "No speech was found in this audio.")
        return
    except RuntimeError as exc:
        logger.error("Transcription failed for {}: {}", platform, type(exc).__name__)
        yield _sse_event("error", 0, "Transcription failed. Please try again.")
        return
    finally:
        if not transferred:
            _remove_audio_file(path)
    yield _sse_event(
        "transcription_ready", 60, f"Transcribed ({len(transcript.text)} chars)"
    )
    yield transcript


async def _article(url: str) -> tuple[Transcript, int]:
    # Article URL — extract text via trafilatura
    try:
        extracted = await extract_from_url(url)
    except (ValueError, FetchBusy) as exc:
        raise HTTPException(400, str(exc)) from None
    except (OSError, RuntimeError, TypeError, KeyError, AttributeError) as exc:
        logger.error("Article extraction failed: {}", type(exc).__name__)
        raise HTTPException(502, "Failed to extract article text") from None
    transcript = from_user_paste(extracted.text, extracted.language)
    transcript.source = f"article:{url}"
    return transcript, extracted.word_count


async def _analysis_event(
    req: AnalyzeRequest, transcript: Transcript, source_type: str
) -> str:
    try:
        result = await analyze_transcript(
            transcript, req.model, source_type=source_type
        )
    except AnalysisError as exc:
        logger.error("Analysis failed: {}", exc)
        recovery = None
        if (
            isinstance(exc, ProviderAccessError)
            and req.model not in (GROQ_CHOICE, VIREONIX_CHOICE)
            and (settings.vireonix_enabled or settings.groq_analysis_available)
        ):
            recovery = {"recovery": "select_provider"}
        return _sse_event("error", 0, exc.public_message, recovery)
    return _sse_event("done", 100, "Analysis complete", result)


async def _media_events(
    req: AnalyzeRequest, platform: str
) -> AsyncGenerator[str, None]:
    yield _sse_event("fetching_subtitles", 10, f"Checking {platform} subtitles...")
    transcript = await _stream_captions(req.url, platform)
    if transcript:
        yield _sse_event("subtitles_ready", 30, "Subtitles loaded")
    else:
        async with aclosing(_audio_events(req.url, platform)) as events:
            async for event in events:
                if isinstance(event, Transcript):
                    transcript = event
                else:
                    yield event
        if transcript is None:
            return
    yield _sse_event("analyzing", 70, "AI is analyzing the content...")
    yield await _analysis_event(req, transcript, req.source_type or "video")


async def _analysis_events(req: AnalyzeRequest) -> AsyncGenerator[str, None]:
    source_type = req.source_type or ""
    platform = detect_platform(req.url) if req.url else None
    try:
        if req.url and platform:
            async with aclosing(_media_events(req, platform)) as events:
                async for event in events:
                    yield event
            return
        elif req.url:
            yield _sse_event("extracting_article", 10, "Extracting article text...")
            source_type = "article"
            transcript, words = await _article(req.url)
            yield _sse_event("article_ready", 30, f"Extracted ({words} words)")
        elif req.text:
            transcript = from_user_paste(req.text)
            source_type = req.source_type or "text"
            yield _sse_event("text_ready", 30, "Text received")
        else:
            yield _sse_event("error", 0, "Provide a video URL or transcript text")
            return
        yield _sse_event("analyzing", 70, "AI is analyzing the content...")
        yield await _analysis_event(req, transcript, source_type)
    except HTTPException as exc:
        yield _sse_event("error", 0, exc.detail)


@router.post("/analyze-stream")
async def analyze_video_stream(req: AnalyzeRequest):
    """SSE endpoint — streams progress stages during analysis."""
    return EventSourceResponse(_guarded_events(req, _analysis_events(req)))


@router.post("/export/anki")
async def export_anki(req: AnkiExportRequest):
    """Export flashcards as Anki .apkg file."""
    if not req.flashcards:
        raise HTTPException(400, "No flashcards to export")

    model_id = random.randrange(1 << 30, 1 << 31)
    deck_id = random.randrange(1 << 30, 1 << 31)

    anki_model = genanki.Model(
        model_id,
        "PodMemory",
        fields=[{"name": "Question"}, {"name": "Answer"}],
        templates=[
            {
                "name": "Card 1",
                "qfmt": "{{Question}}",
                "afmt": '{{FrontSide}}<hr id="answer">{{Answer}}',
            }
        ],
    )

    deck = genanki.Deck(deck_id, req.title)
    for fc in req.flashcards:
        note = genanki.Note(model=anki_model, fields=[fc.q, fc.a])
        deck.add_note(note)

    tmp = tempfile.NamedTemporaryFile(suffix=".apkg", delete=False)
    try:
        genanki.Package(deck).write_to_file(tmp.name)
        tmp.close()
        data = Path(tmp.name).read_bytes()
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    # HTTP headers only support latin-1; use ASCII-safe filename + RFC 5987 for unicode
    ascii_title = (
        "".join(c for c in req.title if c.isascii() and (c.isalnum() or c in " -_"))[
            :50
        ].strip()
        or "podmemory"
    )
    from urllib.parse import quote

    utf8_title = quote(req.title[:50], safe="")
    return Response(
        content=data,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename=\"{ascii_title}.apkg\"; filename*=UTF-8''{utf8_title}.apkg",
        },
    )
