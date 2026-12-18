import asyncio
import sys
from types import SimpleNamespace

import pytest
from urllib.parse import unquote, urlsplit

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


PHASES = ("init", "extract", "cleanup")


class LeakyYDL:
    """Fails in one phase, quoting the proxy the way yt-dlp does; writes stderr and its logger first."""

    fail_in = "extract"

    def __init__(self, options):
        self.options = options
        self._say(f"[generic] connecting via {options.get('proxy')}")
        if self.fail_in == "init":
            raise RuntimeError(f"Unable to set proxy {options.get('proxy')}")

    def _say(self, text):
        log = self.options.get("logger")
        if log is not None:
            log.warning(text)
            log.debug(text)
        else:
            sys.stderr.write(text + "\n")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._say(f"closing session to {self.options.get('proxy')}")
        if self.fail_in == "cleanup":
            raise OSError(f"cannot close proxy connection {self.options.get('proxy')}")
        return False

    def extract_info(self, url, download=False):
        if self.fail_in == "extract":
            raise RuntimeError(f"Unable to connect to proxy {self.options.get('proxy')}")
        return {"subtitles": {}}

    def prepare_filename(self, info):
        return "/nonexistent/podmemory-test-audio"


@pytest.fixture
def leaky(monkeypatch):
    monkeypatch.delenv("YT_PROXY_URL", raising=False)
    monkeypatch.delenv("IG_PROXY_URL", raising=False)
    monkeypatch.setattr(
        audio_transcript,
        "yt_dlp",
        SimpleNamespace(
            YoutubeDL=LeakyYDL,
            utils=SimpleNamespace(download_range_func=lambda *_: None),
        ),
    )
    return LeakyYDL


@pytest.mark.parametrize("secret", [SECRET, "http://agent%40corp:p%40ss%3Aword@proxy.invalid:3128"])
@pytest.mark.parametrize("phase", PHASES)
def test_proxy_stays_out_of_every_output(leaky, monkeypatch, capfd, phase, secret):
    from loguru import logger

    leaky.fail_in = phase
    monkeypatch.setenv("YT_PROXY_URL", secret)
    parts = urlsplit(secret)
    needles = {secret, unquote(secret), parts.username, parts.password,
               unquote(parts.username), unquote(parts.password)}

    lines: list[str] = []
    sink = logger.add(lambda m: lines.append(str(m)), level="DEBUG")
    errors: list[str] = []
    try:
        for call in (audio_transcript.fetch_subtitles, audio_transcript.download_audio):
            with pytest.raises((RuntimeError, OSError)) as err:
                asyncio.run(call("https://youtu.be/x"))
            errors.append(f"{err.type.__name__}: {err.value!r} {err.value}")
            assert err.value.__cause__ is None
            assert err.value.__context__ is None or err.value.__suppress_context__
    finally:
        logger.remove(sink)
    out, err_stream = capfd.readouterr()

    outputs = {"errors": "\n".join(errors), "logs": "\n".join(lines),
               "stdout": out, "stderr": err_stream}
    assert "<proxy>" in outputs["errors"]
    for name, text in outputs.items():
        leaked = [n for n in needles if n and n in text]
        assert not leaked, f"{phase}: {name} contains {leaked}"


def test_without_proxy_errors_are_unchanged(leaky):
    leaky.fail_in = "extract"
    with pytest.raises(RuntimeError, match="Unable to connect to proxy None"):
        asyncio.run(audio_transcript.fetch_subtitles("https://youtu.be/x"))
