"""Extract transcripts from video URLs.

Supported platforms:
- YouTube (via youtube-transcript-api — instant, no API key needed)
- VK Video, Rutube, and others (via yt-dlp + Groq Whisper)
- Manual paste fallback
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from urllib.parse import parse_qs, urlsplit

import youtube_transcript_api as youtube
from requests import PreparedRequest, Response, Session

from .url_guard import FetchBusy, run_fetch

# Noise patterns in YouTube auto-generated subtitles
_NOISE_PATTERNS = re.compile(
    r"\[(?:Music|Applause|Laughter|Cheering|Silence|Inaudible|Foreign)\]",
    re.IGNORECASE,
)
_MULTI_SPACES = re.compile(r"[ \t]+")
_MULTI_NEWLINES = re.compile(r"\n{3,}")


@dataclass
class Transcript:
    text: str
    segments: list[dict]  # [{"start": float, "text": str}, ...]
    source: str  # "youtube_auto", "youtube_manual", "user_paste"
    language: str


_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
    "youtu.be",
    "www.youtu.be",
}


def is_youtube_url(url: str) -> bool:
    """Recognize even malformed links on YouTube so they never become articles."""
    try:
        return (
            urlsplit(url if "://" in url else f"https://{url}").hostname
            in _YOUTUBE_HOSTS
        )
    except ValueError:
        return False


def extract_youtube_id(url: str) -> str | None:
    """Accept exactly one video ID on a known YouTube host."""
    if not is_youtube_url(url):
        return None
    parts = urlsplit(url if "://" in url else f"https://{url}")
    if parts.scheme not in ("https", "http") or parts.username is not None:
        return None
    path = parts.path.rstrip("/")
    if parts.hostname in ("youtu.be", "www.youtu.be"):
        candidate = path.removeprefix("/")
    elif path == "/watch":
        ids = parse_qs(parts.query, keep_blank_values=True).get("v", [])
        candidate = ids[0] if len(ids) == 1 else ""
    else:
        prefix, _, candidate = path.rpartition("/")
        if prefix not in ("/v", "/embed", "/shorts", "/live"):
            return None
    return candidate if re.fullmatch(r"[a-zA-Z0-9_-]{11}", candidate) else None


# Platforms supported via yt-dlp (audio download + Groq Whisper)
_SUPPORTED_PLATFORMS = {
    "vk": re.compile(r"(?:vk\.com/video|vkvideo\.ru|vk\.com/clip)", re.IGNORECASE),
    "rutube": re.compile(r"rutube\.ru/video/", re.IGNORECASE),
    "dzen": re.compile(r"dzen\.ru/(?:video|watch)", re.IGNORECASE),
    "ok": re.compile(r"ok\.ru/video/", re.IGNORECASE),
    "yandex_music": re.compile(
        r"music\.yandex\.(?:ru|com)/album/.+/track/", re.IGNORECASE
    ),
    "twitch": re.compile(r"(?:twitch\.tv/|clips\.twitch\.tv/)", re.IGNORECASE),
    "vimeo": re.compile(r"vimeo\.com/\d+", re.IGNORECASE),
    "soundcloud": re.compile(r"soundcloud\.com/", re.IGNORECASE),
    "telegram": re.compile(r"t\.me/.+/\d+", re.IGNORECASE),
    "rumble": re.compile(r"rumble\.com/", re.IGNORECASE),
    "apple_podcasts": re.compile(r"podcasts\.apple\.com/", re.IGNORECASE),
    "bilibili": re.compile(r"bilibili\.com/video/", re.IGNORECASE),
    "coub": re.compile(r"coub\.com/view/", re.IGNORECASE),
}


def detect_platform(url: str) -> str | None:
    """Detect video platform from URL. Returns platform name or None."""
    if is_youtube_url(url):
        return "youtube"
    for name, pattern in _SUPPORTED_PLATFORMS.items():
        if pattern.search(url):
            return name
    return None


class MissingCaptions(ValueError):
    """Only a confirmed absence of captions allows trying audio."""


class RestrictedVideo(ValueError):
    """A video or its transcript cannot be accessed."""


class _CaptionSession(Session):
    """A timed-out caller must not leave a worker waiting forever."""

    def send(self, request: PreparedRequest, **kwargs: object) -> Response:
        kwargs["timeout"] = (5, 10)
        return super().send(request, **kwargs)


def _read_captions(video_id: str) -> Transcript:
    with _CaptionSession() as session:
        api = youtube.YouTubeTranscriptApi(http_client=session)
        # Prefer manual transcripts, then auto-generated
        tracks = list(api.list(video_id))
        if not tracks:
            raise MissingCaptions
        track = min(tracks, key=lambda item: item.is_generated)
        snippets = list(track.fetch())
    segments = [{"start": s.start, "text": s.text} for s in snippets]
    raw = " ".join(s.text for s in snippets)
    text = clean_transcript(raw) if track.is_generated else raw.strip()
    if not text:
        raise MissingCaptions
    source = "youtube_auto" if track.is_generated else "youtube_manual"
    return Transcript(text, segments, source, track.language_code)


async def get_youtube_transcript(url: str) -> Transcript:
    """Read captions in the bounded fetch pool and redact upstream errors."""
    video_id = extract_youtube_id(url)
    if not video_id:
        raise ValueError("Invalid YouTube URL. Check the link and try again.")
    try:
        return await run_fetch(_read_captions, video_id, timeout=30)
    except (youtube.TranscriptsDisabled, youtube.NoTranscriptFound, MissingCaptions):
        raise MissingCaptions("No subtitles found for this video.") from None
    except (youtube.VideoUnavailable, youtube.VideoUnplayable, youtube.AgeRestricted):
        raise RestrictedVideo("This video is unavailable or restricted.") from None
    except FetchBusy:
        raise
    except Exception:
        raise ValueError(
            "Could not retrieve YouTube subtitles. Try again or upload an authorized file."
        ) from None


def clean_transcript(text: str) -> str:
    """Remove noise from auto-generated subtitles."""
    text = _NOISE_PATTERNS.sub("", text)
    # Deduplicate consecutive identical phrases (common in auto-subs)
    words = text.split()
    cleaned = []
    prev_chunk = ""
    for i in range(0, len(words), 5):
        chunk = " ".join(words[i : i + 5])
        if chunk != prev_chunk:
            cleaned.append(chunk)
        prev_chunk = chunk
    text = " ".join(cleaned)
    text = _MULTI_SPACES.sub(" ", text)
    text = _MULTI_NEWLINES.sub("\n\n", text)
    return text.strip()


def from_user_paste(text: str, language: str = "unknown") -> Transcript:
    return Transcript(
        text=text.strip(),
        segments=[],
        source="user_paste",
        language=language,
    )
