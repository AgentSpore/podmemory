"""Keep server-side fetches of visitor-supplied URLs on the public internet."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TypeVar

import httpx

MESSAGE = "This address cannot be fetched. Use a public http or https link."
ALLOWED_PORTS = {80, 443}
_RESOLVE_TIMEOUT = 5
# The well-known NAT64 prefix carries an IPv4 address in its last 32 bits.
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
# Domains of the platforms handed to yt-dlp; subdomains are included.
_PLATFORM_DOMAINS = (
    "vk.com", "vkvideo.ru", "rutube.ru", "dzen.ru", "ok.ru", "music.yandex.ru",
    "music.yandex.com", "twitch.tv", "vimeo.com", "soundcloud.com", "t.me",
    "rumble.com", "podcasts.apple.com", "bilibili.com", "coub.com",
)


_Result = TypeVar("_Result")


class UnsafeURL(ValueError):
    """One text for every reason, so a reply never describes the network."""

    def __init__(self) -> None:
        super().__init__(MESSAGE)


class UnsupportedLink(UnsafeURL):
    """A platform page that no dedicated extractor reads."""

    def __init__(self) -> None:
        ValueError.__init__(self, "This link is not supported. Paste the direct link to the video.")


class FetchBusy(Exception):
    """No fetch can be served now."""

    def __init__(self, message: str = "The service is busy. Please try again in a moment.") -> None:
        super().__init__(message)


class FetchTooSlow(FetchBusy):
    def __init__(self) -> None:
        super().__init__("The link took too long to answer. Please try again.")


class FetchPool:
    """Threads for one kind of visitor fetch; a full pool refuses at once.

    A slot is held for as long as its thread works, so nothing queues.
    """

    def __init__(self, size: int, name: str) -> None:
        self.size = size
        self.slots = threading.BoundedSemaphore(size)
        self._threads = ThreadPoolExecutor(max_workers=size, thread_name_prefix=name)

    def submit(self, func: Callable[..., _Result], *args: object) -> Future[_Result]:
        if not self.slots.acquire(blocking=False):
            raise FetchBusy
        try:
            future = self._threads.submit(func, *args)
        except BaseException:
            self.slots.release()
            raise
        future.add_done_callback(lambda _: self.slots.release())
        return future


# Visitor fetches get their own threads, so DNS and other work are never queued behind them.
# Audio downloads are long, so they do not share slots with the short fetches.
SHORT_FETCHES = FetchPool(8, "fetch")
AUDIO_FETCHES = FetchPool(3, "audio")


def _discard_result(future: Future, discard: Callable) -> None:
    if not future.cancelled() and not future.exception():
        discard(future.result())


async def run_fetch(
    func: Callable[..., _Result],
    *args: object,
    timeout: float,
    discard: Callable[[_Result], None] | None = None,
    pool: FetchPool = SHORT_FETCHES,
) -> _Result:
    """Run a blocking fetch in a fetch pool, or raise FetchBusy when no thread is free.

    The slot is released when the thread ends, not when the caller stops waiting.
    `discard` receives a result that arrives after the caller has gone.
    """
    future = pool.submit(func, *args)
    try:
        return await asyncio.wait_for(asyncio.wrap_future(future), timeout)
    except (TimeoutError, asyncio.CancelledError) as error:
        if discard:
            future.add_done_callback(lambda done: _discard_result(done, discard))
        if isinstance(error, TimeoutError):
            raise FetchTooSlow from None
        raise


async def resolve(host: str, port: int) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    if ip.version == 6:
        if ip in _NAT64:
            return is_public(str(ipaddress.ip_address(int(ip) & 0xFFFFFFFF)))
        if ip.is_site_local:
            return False
    return ip.is_global and not (ip.is_multicast or ip.is_reserved)


def _is_odd_ipv4(host: str) -> bool:
    """Decimal, octal, hex and short IPv4 spellings that resolvers still accept."""
    last = host.rsplit(".", 1)[-1]
    if not (last.isdigit() or last.startswith("0x")):
        return False
    try:
        ipaddress.IPv4Address(host)
    except ValueError:
        return True
    return False


def _parse(url: str) -> httpx.URL:
    # Parsers disagree on backslashes and whitespace, so neither is accepted.
    if "\\" in url or any(c.isspace() or not c.isprintable() for c in url):
        raise UnsafeURL
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, ValueError):
        raise UnsafeURL from None
    authority = url.partition("://")[2].split("/")[0].split("?")[0].split("#")[0]
    if parsed.scheme not in ("http", "https") or "@" in authority or not parsed.raw_host:
        raise UnsafeURL
    return parsed


def _ascii_host(url: httpx.URL) -> str:
    # url.host decodes punycode strictly and raises on names that resolvers accept.
    return url.raw_host.decode("ascii").lower().rstrip(".")


async def _require_public_host(url: httpx.URL) -> None:
    host = _ascii_host(url)
    port = url.port or (443 if url.scheme == "https" else 80)
    if port not in ALLOWED_PORTS or host.split(".")[-1] == "localhost" or _is_odd_ipv4(host):
        raise UnsafeURL
    try:
        addresses = await asyncio.wait_for(resolve(host, port), _RESOLVE_TIMEOUT)
        if addresses and all(is_public(address) for address in addresses):
            return
    except (OSError, ValueError):
        pass
    raise UnsafeURL


async def check_url(url: str, platform: str | None = None) -> str:
    """Return the URL to use, or raise UnsafeURL. A missing scheme means https."""
    url = url.strip()
    if "://" not in url:
        url = f"https://{url}"
    parsed = _parse(url)
    if platform and platform != "youtube":
        host = _ascii_host(parsed)
        if not any(host == d or host.endswith(f".{d}") for d in _PLATFORM_DOMAINS):
            raise UnsafeURL
    await _require_public_host(parsed)
    return url
