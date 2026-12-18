import asyncio
from types import SimpleNamespace

import pytest

from podmemory.services import audio_transcript

SECRET = "socks5://user:s3cret@proxy.invalid:1080"


class FakeYDL:
    calls: list[dict] = []

    def __init__(self, options):
        self.options = options
        FakeYDL.calls.append(options)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, url, download=False):
        raise RuntimeError(f"Unable to connect to proxy {self.options.get('proxy')}")


@pytest.fixture
def ydl(monkeypatch):
    FakeYDL.calls = []
    monkeypatch.delenv("YT_PROXY_URL", raising=False)
    monkeypatch.delenv("IG_PROXY_URL", raising=False)
    monkeypatch.setattr(
        audio_transcript,
        "yt_dlp",
        SimpleNamespace(
            YoutubeDL=FakeYDL,
            utils=SimpleNamespace(download_range_func=lambda *_: None),
        ),
    )
    return FakeYDL


def run_both_calls():
    with pytest.raises(RuntimeError) as sub_err:
        asyncio.run(audio_transcript.fetch_subtitles("https://youtu.be/x"))
    with pytest.raises(RuntimeError) as dl_err:
        asyncio.run(audio_transcript.download_audio("https://youtu.be/x"))
    return [str(sub_err.value), str(dl_err.value)]


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"YT_PROXY_URL": "http://yt.invalid:8080"}, "http://yt.invalid:8080"),
        ({"IG_PROXY_URL": "http://ig.invalid:8080"}, "http://ig.invalid:8080"),
        (
            {"YT_PROXY_URL": "http://yt.invalid:8080", "IG_PROXY_URL": "http://ig.invalid:8080"},
            "http://yt.invalid:8080",
        ),
    ],
)
def test_every_call_gets_the_proxy(ydl, monkeypatch, env, expected):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    run_both_calls()
    assert len(ydl.calls) == 2
    assert [c["proxy"] for c in ydl.calls] == [expected, expected]


def test_no_proxy_key_without_variables(ydl):
    run_both_calls()
    assert len(ydl.calls) == 2
    assert all("proxy" not in c for c in ydl.calls)


def test_empty_variable_means_no_proxy(ydl, monkeypatch):
    monkeypatch.setenv("YT_PROXY_URL", "")
    run_both_calls()
    assert all("proxy" not in c for c in ydl.calls)


def test_proxy_url_stays_out_of_logs_and_errors(ydl, monkeypatch):
    from loguru import logger

    monkeypatch.setenv("YT_PROXY_URL", SECRET)
    lines: list[str] = []
    sink = logger.add(lambda m: lines.append(str(m)), level="DEBUG")
    try:
        errors = run_both_calls()
    finally:
        logger.remove(sink)
    assert [c["proxy"] for c in ydl.calls] == [SECRET, SECRET]
    assert not any("s3cret" in text for text in errors + lines)
