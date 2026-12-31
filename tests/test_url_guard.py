"""Visitor URLs may reach public http(s) addresses only."""

import asyncio
import gzip
import ipaddress
import json
import shutil
import socket
import threading
import tracemalloc
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from trafilatura import downloads

from podmemory.api import analyze
from podmemory.services import audio_transcript, text_extract, url_guard
from podmemory.services.url_guard import MESSAGE, UnsafeURL, check_url

PUBLIC = "93.184.215.14"
FETCH_FAILED = "Failed to fetch URL. Check the link and try again."


def resolves_to(monkeypatch, table: dict[str, list[str]]):
    """Literal addresses resolve to themselves, every other name is public unless listed."""

    async def resolve(host, port):
        if host in table:
            return table[host]
        try:
            return [str(ipaddress.ip_address(host))]
        except ValueError:
            return [PUBLIC]

    monkeypatch.setattr(url_guard, "resolve", resolve)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/a",
        "gopher://example.com/",
        "http://user:pw@example.com/",
        "http://@example.com/",
        "http://example.com:8080/",
        "http://example.com:22/",
        "http://example.com:abc/",
        "http:///path",
        "http://",
        "http://127.0.0.1\\@example.com/",
        "http://example.com/a b",
        "http://example.com/a\\b",
        "http://example.com/a\tb",
        "http://127.0.0.1/",
        "http://10.1.2.3/",
        "http://192.168.0.1/",
        "http://172.16.0.1/",
        "http://169.254.169.254/latest",
        "http://100.64.0.1/",
        "http://224.0.0.1/",
        "http://240.0.0.1/",
        "http://255.255.255.255/",
        "http://0.0.0.0/",
        "http://[::1]/",
        "http://[::]/",
        "http://[fe80::1]/",
        "http://[fc00::1]/",
        "http://[ff02::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://[::127.0.0.1]/",
        "http://[2002:7f00:1::]/",
        "http://[64:ff9b::7f00:1]/",
        "http://[64:ff9b:1::a00:1]/",
        "http://[fec0::1]/",
        "http://[4000::1]/",
        "http://2130706433/",
        "http://0x7f000001/",
        "http://017700000001/",
        "http://127.1/",
        "http://0x7f.0.0.1/",
        "http://127.0.0.1./",
        "http://localhost/",
        "http://LOCALHOST./",
        "http://api.localhost/",
        "http://mixed.test/",
        "http://inside.test/",
        "http://empty.test/",
    ],
)
async def test_rejected_with_one_text(monkeypatch, url):
    resolves_to(
        monkeypatch,
        {
            "example.com": [PUBLIC],
            "mixed.test": [PUBLIC, "10.0.0.1"],
            "inside.test": ["10.0.0.1"],
            "empty.test": [],
        },
    )
    with pytest.raises(UnsafeURL) as error:
        await check_url(url)
    assert str(error.value) == MESSAGE


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "url, normalized",
    [
        ("https://example.com/a?b=1", "https://example.com/a?b=1"),
        ("http://example.com:80/", "http://example.com:80/"),
        ("https://example.com./", "https://example.com./"),
        ("example.com/watch", "https://example.com/watch"),
    ],
)
async def test_public_accepted(url, normalized):
    assert await check_url(url) == normalized


@pytest.mark.asyncio
async def test_slow_resolver_is_rejected(monkeypatch):
    async def hang(host, port):
        await asyncio.sleep(30)

    monkeypatch.setattr(url_guard, "resolve", hang)
    monkeypatch.setattr(url_guard, "_RESOLVE_TIMEOUT", 0.05)
    with pytest.raises(UnsafeURL):
        await check_url("http://example.com/")


@pytest.mark.parametrize(
    "address, public",
    [
        ("::ffff:127.0.0.1", False),
        ("::ffff:8.8.8.8", True),
        ("2002:7f00:1::", False),
        ("64:ff9b::7f00:1", False),
        ("64:ff9b::808:808", True),
        ("64:ff9b:1:a00:0:100:808:808", False),
        ("8.8.8.8", True),
        ("2606:4700::1111", True),
    ],
)
def test_is_public_embedded_forms(address, public):
    assert url_guard.is_public(address) is public


@pytest.mark.asyncio
async def test_resolver_failure_is_rejected(monkeypatch):
    async def fail(host, port):
        raise socket.gaierror("unknown")

    monkeypatch.setattr(url_guard, "resolve", fail)
    with pytest.raises(UnsafeURL):
        await check_url("http://example.com/")


class _V6Server(HTTPServer):
    address_family = socket.AF_INET6


@pytest.fixture()
def stubs(monkeypatch):
    """Allowed stub on ::1 (let through for the test), forbidden stub on 127.0.0.1."""
    hits: dict[str, list] = {"allowed": [], "forbidden": []}
    routes: dict[str, tuple[int, dict, bytes]] = {}

    def handler(name):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                hits[name].append(self.path)
                status, headers, body = routes.get(
                    self.path, (200, {}, b"A subtitle line. " * 10)
                )
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                pass

        return Handler

    servers = [
        _V6Server(("::1", 0), handler("allowed")),
        HTTPServer(("127.0.0.1", 0), handler("forbidden")),
    ]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    allowed, forbidden = (server.server_address[1] for server in servers)
    real = downloads._vet_peer
    monkeypatch.setattr(
        downloads, "_vet_peer", lambda ip: None if ip == "::1" else real(ip)
    )
    yield (
        f"http://[::1]:{allowed}",
        f"http://127.0.0.1:{forbidden}/secret",
        routes,
        hits,
    )
    for server in servers:
        server.shutdown()
        server.server_close()


def subtitles_at(monkeypatch, sub_url: str):
    ydl = MagicMock()
    ydl.__enter__.return_value.extract_info.return_value = {
        "subtitles": {"en": [{"ext": "vtt", "url": sub_url}]},
    }
    factory = MagicMock(return_value=ydl)
    monkeypatch.setattr(audio_transcript.yt_dlp, "YoutubeDL", factory)
    return factory


@pytest.mark.asyncio
async def test_subtitles_use_dedicated_extractors(stubs, monkeypatch):
    base, _, _, _ = stubs
    factory = subtitles_at(monkeypatch, f"{base}/s.vtt")
    result = await audio_transcript.fetch_subtitles("https://rutube.ru/video/x")
    assert result is not None
    assert "A subtitle line." in result["text"]
    assert factory.call_args.args[0]["allowed_extractors"] == ["default", "-generic"]


@pytest.mark.asyncio
@pytest.mark.parametrize("through_redirect", [False, True])
async def test_internal_subtitle_address_is_never_requested(
    stubs, monkeypatch, through_redirect
):
    base, secret, routes, hits = stubs
    routes["/s.vtt"] = (302, {"Location": secret}, b"")
    subtitles_at(monkeypatch, f"{base}/s.vtt" if through_redirect else secret)
    assert await audio_transcript.fetch_subtitles("https://rutube.ru/video/x") is None
    assert hits == {"allowed": ["/s.vtt"] if through_redirect else [], "forbidden": []}


@pytest.mark.asyncio
async def test_subtitle_error_reply_is_not_used(stubs, monkeypatch):
    base, _, routes, _ = stubs
    routes["/s.vtt"] = (404, {}, b"Not found, but long enough to pass. " * 10)
    subtitles_at(monkeypatch, f"{base}/s.vtt")
    assert await audio_transcript.fetch_subtitles("https://rutube.ru/video/x") is None


@pytest.mark.asyncio
async def test_compressed_reply_stays_bounded(stubs, monkeypatch):
    base, _, routes, _ = stubs
    body = gzip.compress(gzip.compress(b"0" * (200 * 1024 * 1024), 9), 9)
    routes["/s.vtt"] = (200, {"Content-Encoding": "gzip, gzip"}, body)
    subtitles_at(monkeypatch, f"{base}/s.vtt")
    tracemalloc.start()
    try:
        assert (
            await audio_transcript.fetch_subtitles("https://rutube.ru/video/x") is None
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 100 * 1024 * 1024, f"peak {peak >> 20} MiB"


@pytest.mark.parametrize(
    "url, expected",
    [
        (
            "https://m.rutube.ru/video/0123456789abcdef0123456789abcdef/",
            "https://rutube.ru/video/0123456789abcdef0123456789abcdef/",
        ),
        (
            "https://m.bilibili.com/video/BV1xx411c7mD",
            "https://www.bilibili.com/video/BV1xx411c7mD",
        ),
        ("https://t.me/s/channel/123", "https://t.me/channel/123"),
    ],
)
def test_mobile_links_are_rewritten_without_a_fetch(monkeypatch, url, expected):
    monkeypatch.setattr(
        audio_transcript, "fetch_response", MagicMock(side_effect=AssertionError)
    )
    assert audio_transcript.extractor_url(url) == expected


@pytest.mark.parametrize(
    "final, status",
    [
        ("https://soundcloud.com/artist/track", 502),
        ("https://attacker.example/x", 400),
        ("https://vimeo.com@127.0.0.1/1", 400),
        ("https://vimeo.com.attacker.example/1", 400),
        (None, 400),
    ],
)
def test_share_link_is_resolved_and_checked_again(
    client, monkeypatch, fetchers, final, status
):
    fetch = MagicMock(return_value=MagicMock(url=final) if final else None)
    monkeypatch.setattr(audio_transcript, "fetch_response", fetch)
    fetchers["transcribe_url"].side_effect = RuntimeError("stop")
    reply = client.post("/api/analyze", json={"url": "https://on.soundcloud.com/AbC"})
    assert reply.status_code == status
    assert (
        fetch.call_args.kwargs["config"].getboolean("DEFAULT", "INSECURE_SSL_FALLBACK")
        is False
    )
    if status == 400:
        assert "not supported" in reply.json()["detail"]
        assert not fetchers["transcribe_url"].called
    else:
        assert fetchers["transcribe_url"].call_args.args == (final, "soundcloud")


def test_redirect_to_an_extractor_outside_the_platform_is_refused(
    client, monkeypatch, fetchers
):
    response = MagicMock(url="https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    monkeypatch.setattr(
        audio_transcript, "fetch_response", MagicMock(return_value=response)
    )
    reply = client.post("/api/analyze", json={"url": "https://on.soundcloud.com/AbC"})
    assert (reply.status_code, reply.json()["detail"]) == (400, MESSAGE)
    assert not fetchers["transcribe_url"].called


@pytest.fixture()
def fetchers(monkeypatch):
    spies = {
        name: AsyncMock()
        for name in (
            "get_youtube_transcript",
            "transcribe_url",
            "fetch_subtitles",
            "download_audio",
            "extract_from_url",
        )
    }
    for name, spy in spies.items():
        monkeypatch.setattr(analyze, name, spy)
    return spies


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/a",
        "http://127.0.0.1/?v=abcdefghijk",
        "http://127.0.0.1/rutube.ru/video/1",
        "https://attacker.example/rutube.ru/video/1",
        "https://evilvk.com/video1",
    ],
)
def test_handlers_refuse_before_any_fetch(client, monkeypatch, fetchers, url):
    resolves_to(monkeypatch, {"attacker.example": [PUBLIC], "evilvk.com": [PUBLIC]})
    plain = client.post("/api/analyze", json={"url": url})
    stream = client.post("/api/analyze-stream", json={"url": url})
    event = json.loads(stream.text.split("data: ", 1)[1].splitlines()[0])
    assert (plain.status_code, plain.json()["detail"]) == (400, MESSAGE)
    assert (event["stage"], event["message"]) == ("error", MESSAGE)
    assert not any(spy.called for spy in fetchers.values())


def test_audio_download_uses_dedicated_extractors(monkeypatch):
    factory = MagicMock(side_effect=RuntimeError("stop"))
    monkeypatch.setattr(audio_transcript.yt_dlp, "YoutubeDL", factory)
    with pytest.raises(RuntimeError):
        asyncio.run(audio_transcript.download_audio("https://rutube.ru/video/x"))
    assert factory.call_args.args[0]["allowed_extractors"] == ["default", "-generic"]


@pytest.mark.parametrize("url", ["https://xn--i-7iq.ws/", "https://xn--a.com/"])
def test_punycode_host_gets_a_normal_reply(client, monkeypatch, url):
    fetch = MagicMock(return_value=None)
    monkeypatch.setattr(text_extract.trafilatura, "fetch_url", fetch)
    plain = client.post("/api/analyze", json={"url": url})
    stream = client.post("/api/analyze-stream", json={"url": url})
    events = [
        json.loads(line[6:])
        for line in stream.text.splitlines()
        if line.startswith("data: ")
    ]
    assert (plain.status_code, plain.json()["detail"]) == (400, FETCH_FAILED)
    assert (events[-1]["stage"], events[-1]["message"]) == ("error", FETCH_FAILED)
    assert fetch.call_args.args == (url,)


@pytest.mark.asyncio
async def test_article_is_extracted(stubs):
    base, _, routes, _ = stubs
    page = (
        b"<html><body><article><p>"
        + b"A readable sentence of the article. " * 20
        + b"</p></article></body></html>"
    )
    routes["/a"] = (200, {"Content-Type": "text/html"}, page)
    assert (
        "readable sentence" in (await text_extract.extract_from_url(f"{base}/a")).text
    )


@pytest.mark.asyncio
async def test_article_redirect_to_an_internal_address_is_never_requested(stubs):
    base, secret, routes, hits = stubs
    routes["/a"] = (302, {"Location": secret}, b"")
    with pytest.raises(ValueError, match=FETCH_FAILED):
        await text_extract.extract_from_url(f"{base}/a")
    assert hits == {"allowed": ["/a"], "forbidden": []}


@pytest.mark.asyncio
async def test_oversized_article_is_refused(stubs):
    base, _, routes, _ = stubs
    page = (
        b"<html><body><article><p>"
        + b"A readable sentence of the article. " * 600_000
        + b"</p></article></body></html>"
    )
    routes["/a"] = (200, {"Content-Type": "text/html"}, page)
    with pytest.raises(ValueError, match=FETCH_FAILED):
        await text_extract.extract_from_url(f"{base}/a")


@pytest.fixture()
def slow():
    """A stub fetch that holds its thread until the test lets it go."""
    release = threading.Event()
    yield release
    release.set()


def free_slots(pool=url_guard.SHORT_FETCHES) -> int:
    taken = 0
    while pool.slots.acquire(blocking=False):
        taken += 1
    for _ in range(taken):
        pool.slots.release()
    return taken


async def finished(*tasks, pool=url_guard.SHORT_FETCHES):
    await asyncio.gather(*tasks, return_exceptions=True)
    for _ in range(100):
        if free_slots(pool) == pool.size:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"slots leaked: {free_slots(pool)} free")


@pytest.mark.asyncio
async def test_full_pool_answers_busy_while_the_address_check_works(slow):
    tasks = [
        asyncio.create_task(url_guard.run_fetch(slow.wait, 1, timeout=1))
        for _ in range(url_guard.SHORT_FETCHES.size)
    ]
    await asyncio.sleep(0)
    with pytest.raises(url_guard.FetchBusy, match="busy"):
        await asyncio.wait_for(url_guard.run_fetch(str, "x", timeout=1), 0.5)
    assert await check_url("http://example.com/") == "http://example.com/"
    slow.set()
    await finished(*tasks)
    assert await url_guard.run_fetch(str, "x", timeout=1) == "x"


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["timeout", "cancel"])
async def test_abandoned_fetch_keeps_its_slot_until_the_thread_ends(slow, how):
    discarded = []
    task = asyncio.create_task(
        url_guard.run_fetch(
            lambda: slow.wait(1) and "late",
            timeout=0.05 if how == "timeout" else 1,
            discard=discarded.append,
        )
    )
    await asyncio.sleep(0.01)
    if how == "cancel":
        task.cancel()
    with pytest.raises(
        url_guard.FetchTooSlow if how == "timeout" else asyncio.CancelledError
    ):
        await task
    assert (free_slots(), discarded) == (url_guard.SHORT_FETCHES.size - 1, [])
    slow.set()
    await finished()
    assert discarded == ["late"]


def test_abandoned_download_is_removed(tmp_path):
    folder = tmp_path / "podmemory_x"
    folder.mkdir()
    (folder / "audio.mp3").write_bytes(b"x")
    audio_transcript._remove_download(folder / "audio.mp3")
    assert not folder.exists()


@contextmanager
def filled(pool):
    for _ in range(pool.size):
        assert pool.slots.acquire(blocking=False)
    try:
        yield
    finally:
        for _ in range(pool.size):
            pool.slots.release()


@pytest.fixture()
def no_free_slot():
    with filled(url_guard.SHORT_FETCHES):
        yield


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/article",
        "https://rutube.ru/video/0123456789abcdef0123456789abcdef/",
        "https://on.soundcloud.com/AbC",
    ],
)
def test_endpoints_answer_busy(client, no_free_slot, url):
    plain = client.post("/api/analyze", json={"url": url})
    stream = client.post("/api/analyze-stream", json={"url": url})
    events = [
        json.loads(line[6:])
        for line in stream.text.splitlines()
        if line.startswith("data: ")
    ]
    assert plain.status_code == 503 and "busy" in plain.json()["detail"]
    assert events[-1]["stage"] == "error" and "busy" in events[-1]["message"]


def test_youtube_audio_answers_busy(client):
    with filled(url_guard.AUDIO_FETCHES):
        reply = client.get("/api/youtube-audio/dQw4w9WgXcQ")
    assert reply.status_code == 503


def test_punycode_host_posing_as_a_platform_is_refused(client, fetchers):
    reply = client.post(
        "/api/analyze", json={"url": "https://xn--i-7iq.ws/rutube.ru/video/1"}
    )
    assert (reply.status_code, reply.json()["detail"]) == (400, MESSAGE)


def test_busy_at_download_time_is_reported(client, monkeypatch, fetchers):
    url = "https://rutube.ru/video/0123456789abcdef0123456789abcdef/"
    fetchers["fetch_subtitles"].return_value = None
    fetchers["transcribe_url"].side_effect = url_guard.FetchBusy()
    fetchers["download_audio"].side_effect = url_guard.FetchBusy()
    plain = client.post("/api/analyze", json={"url": url})
    stream = client.post("/api/analyze-stream", json={"url": url})
    events = [
        json.loads(line[6:])
        for line in stream.text.splitlines()
        if line.startswith("data: ")
    ]
    assert plain.status_code == 503 and "busy" in plain.json()["detail"]
    assert events[-1]["stage"] == "error" and "busy" in events[-1]["message"]


@pytest.mark.asyncio
async def test_full_audio_slots_do_not_refuse_an_article(stubs):
    base, _, routes, _ = stubs
    page = (
        b"<html><body><article><p>"
        + b"A readable sentence of the article. " * 20
        + b"</p></article></body></html>"
    )
    routes["/a"] = (200, {"Content-Type": "text/html"}, page)
    with filled(url_guard.AUDIO_FETCHES):
        assert (
            "readable sentence"
            in (await text_extract.extract_from_url(f"{base}/a")).text
        )


@pytest.mark.asyncio
async def test_full_short_slots_do_not_refuse_audio(no_free_slot, monkeypatch):
    monkeypatch.setattr(
        audio_transcript.yt_dlp,
        "YoutubeDL",
        MagicMock(side_effect=RuntimeError("reached")),
    )
    with pytest.raises(RuntimeError, match="reached"):
        await audio_transcript.download_audio("https://rutube.ru/video/x")


def test_audio_has_fewer_slots_than_short_fetches():
    assert (url_guard.AUDIO_FETCHES.size, url_guard.SHORT_FETCHES.size) == (3, 8)


def test_refused_submit_frees_the_slot():
    pool = url_guard.FetchPool(1, "closed")
    pool._threads.shutdown()
    with pytest.raises(RuntimeError):
        asyncio.run(url_guard.run_fetch(str, "x", timeout=1, pool=pool))
    assert free_slots(pool) == 1


def downloader_writing(monkeypatch, tmp_path, name: str, then):
    """A YoutubeDL stub that writes a file into the download directory and calls `then`."""

    def factory(options):
        def extract_info(url, download):
            (Path(options["outtmpl"]).parent / name).write_bytes(b"x")
            then()
            return {}

        ydl = MagicMock()
        ydl.__enter__.return_value.extract_info.side_effect = extract_info
        return ydl

    monkeypatch.setattr(audio_transcript.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(audio_transcript.yt_dlp, "YoutubeDL", factory)


@pytest.mark.asyncio
async def test_failed_download_leaves_no_files(monkeypatch, tmp_path):
    downloader_writing(
        monkeypatch,
        tmp_path,
        "audio.m4a.part",
        MagicMock(side_effect=RuntimeError("broken")),
    )
    with pytest.raises(RuntimeError, match="broken"):
        await audio_transcript.download_audio("https://rutube.ru/video/x")
    assert list(tmp_path.iterdir()) == []


def test_removal_takes_a_second_file_too(tmp_path):
    folder = tmp_path / "podmemory_x"
    folder.mkdir()
    for name in ("audio.mp3", "audio.m4a"):
        (folder / name).write_bytes(b"x")
    audio_transcript._remove_download(folder / "audio.mp3")
    assert not folder.exists()


@pytest.mark.asyncio
async def test_audio_arriving_after_the_limit_is_removed(monkeypatch, tmp_path, slow):
    downloader_writing(monkeypatch, tmp_path, "audio.mp3", lambda: slow.wait(1))
    monkeypatch.setattr(audio_transcript, "_DOWNLOAD_TIMEOUT", 0.05)
    with pytest.raises(url_guard.FetchTooSlow):
        await audio_transcript.download_audio("https://rutube.ru/video/x")
    slow.set()
    await finished(pool=url_guard.AUDIO_FETCHES)
    for _ in range(100):
        if not list(tmp_path.iterdir()):
            break
        await asyncio.sleep(0.01)
    assert list(tmp_path.iterdir()) == []


@pytest.fixture()
def stalled_media(slow):
    """A media server that sends headers and then nothing."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.send_header("Content-Length", "1000000")
            self.end_headers()
            slow.wait(20)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/a.mp3"
    slow.set()
    server.shutdown()
    server.server_close()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
@pytest.mark.asyncio
async def test_stalled_media_server_ends_the_download(
    monkeypatch, tmp_path, stalled_media
):
    monkeypatch.setattr(audio_transcript.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(audio_transcript, "_EXTRACTORS", ["generic"])
    monkeypatch.setattr(audio_transcript, "_MEDIA_IO_TIMEOUT", 1)
    monkeypatch.setattr(audio_transcript, "_DOWNLOAD_TIMEOUT", 10)
    with pytest.raises(audio_transcript.yt_dlp.utils.DownloadError):
        await audio_transcript.download_audio(stalled_media)
    await finished(pool=url_guard.AUDIO_FETCHES)
    assert list(tmp_path.iterdir()) == []
