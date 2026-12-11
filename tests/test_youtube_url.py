"""Host-aware YouTube URL extraction and platform classification."""

import pytest

from podmemory.services.transcript import detect_platform, extract_youtube_id, is_youtube_url


VIDEO_ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        (f"https://youtube.com/watch?v={VIDEO_ID}", VIDEO_ID),
        (f"https://www.youtube.com/watch?v={VIDEO_ID}", VIDEO_ID),
        (f"https://m.youtube.com/watch?v={VIDEO_ID}", VIDEO_ID),
        (f"https://music.youtube.com/watch?v={VIDEO_ID}&list=RD{VIDEO_ID}", VIDEO_ID),
        (f"http://www.youtube.com/watch?feature=shared&v={VIDEO_ID}&t=42", VIDEO_ID),
        (f"https://www.youtube.com/embed/{VIDEO_ID}", VIDEO_ID),
        (f"https://www.youtube-nocookie.com/embed/{VIDEO_ID}?rel=0", VIDEO_ID),
        (f"https://youtube.com/shorts/{VIDEO_ID}", VIDEO_ID),
        (f"https://m.youtube.com/shorts/{VIDEO_ID}?feature=share", VIDEO_ID),
        (f"https://www.youtube.com/v/{VIDEO_ID}", VIDEO_ID),
        (f"https://youtu.be/{VIDEO_ID}", VIDEO_ID),
        (f"https://youtu.be/{VIDEO_ID}?si=tracking-value", VIDEO_ID),
        # URL components and letter case do not change the video identity.
        (f"https://YOUTUBE.COM/watch?v={VIDEO_ID}", VIDEO_ID),
        (f"https://YoUtU.BE/{VIDEO_ID}", VIDEO_ID),
        ("https://youtube.com/watch?v=abcdefghijk", "abcdefghijk"),
    ],
)
def test_supported_youtube_forms_return_exact_id(url: str, expected: str):
    assert extract_youtube_id(url) == expected
    assert is_youtube_url(url) is True
    assert detect_platform(url) == "youtube"


@pytest.mark.parametrize(
    "url",
    [
        # The bug report's foreign-host query-string case.
        f"https://example.com/watch?v={VIDEO_ID}",
        f"https://notyoutube.com/watch?v={VIDEO_ID}",
        f"https://youtube.com.example.org/watch?v={VIDEO_ID}",
        f"https://evil.youtube.com/watch?v={VIDEO_ID}",
        f"https:// youtube.com/watch?v={VIDEO_ID}",
        f"https://user:pass@example.com/watch?v={VIDEO_ID}",
        # Non-HTTP schemes must not inherit YouTube recognition.
        f"javascript:https://youtube.com/watch?v={VIDEO_ID}",
        f"data:text/plain,https://youtube.com/watch?v={VIDEO_ID}",
        f"ftp://youtube.com/watch?v={VIDEO_ID}",
        f"//youtube.com/watch?v={VIDEO_ID}",
        # Recognized hosts without a supported video location.
        "https://youtube.com/",
        "https://www.youtube.com/feed/trending",
        "https://music.youtube.com/watch",
        "https://youtu.be/",
        # Malformed or ambiguous identifiers (wrong length or duplicate v).
        "https://youtube.com/watch?v=short",
        "https://youtube.com/watch?v=" + "x" * 12,
        "https://youtube.com/embed/short",
        "https://youtube.com/shorts/" + "x" * 12,
        "https://youtu.be/short",
        f"https://youtube.com/watch?v={VIDEO_ID}&v=aaaaaaaaaaa",
        # Non-string and empty input.
        "",
        "not-a-url",
    ],
)
def test_foreign_invalid_or_unsupported_urls_return_none(url: str):
    assert extract_youtube_id(url) is None
    assert is_youtube_url(url) is False
    assert detect_platform(url) != "youtube"


def test_non_string_input_returns_none():
    assert extract_youtube_id(None) is None  # type: ignore[arg-type]
    assert extract_youtube_id(123) is None  # type: ignore[arg-type]


def test_lookalike_host_falls_through_to_its_actual_platform():
    # Existing broad platform detection still works independently.
    assert detect_platform("https://vimeo.com/123456789") == "vimeo"
