"""Content-free first-party metrics. Ignore malformed events without echoing input."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from tempfile import gettempdir
from uuid import UUID

from fastapi import APIRouter, Request, Response
from starlette.concurrency import run_in_threadpool

from ..services.usage import COHORTS, EVENTS, DailyUsage

router = APIRouter()
usage = DailyUsage(Path(gettempdir()) / "pm-counts")
HOSTS = {"podmemory.agentspore.com", "podmemory.agentspore.ru"}
EXCLUDE = re.compile(
    "bot|crawler|spider|headless|phantom|selenium|playwright|puppeteer|preview|"
    "lighthouse|monitor|inspectiontool|slurp|chatgpt-user|claude-user|perplexity-user",
    re.I,
)


def eligible(request: Request) -> bool:
    headers = request.headers
    host = headers.get("host")
    agent = headers.get("user-agent", "")
    return (
        host in HOSTS
        and headers.get("origin") == f"https://{host}"
        and headers.get("sec-fetch-site") == "same-origin"
        and headers.get("content-type") == "application/json"
        and not request.url.query
        and not any(k in headers for k in ("x-pm-test", "x-pm-internal"))
        and headers.get("dnt") != "1"
        and headers.get("sec-gpc") != "1"
        and agent.startswith("Mozilla/")
        and any(s in agent for s in ("Chrome/", "Firefox/", "Safari/"))
        and not EXCLUDE.search(agent)
    )


async def limited_body(request: Request) -> bytearray:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 160:
            return bytearray()
        body.extend(chunk)
    return body


@router.post("/api/usage", include_in_schema=False)
async def record_usage(request: Request) -> Response:
    ack = Response(status_code=204)
    if not eligible(request):
        return ack
    body = await limited_body(request)
    try:
        data = json.loads(body)
        if not isinstance(data, dict) or data.keys() != {"event", "day_id", "cohort"}:
            return ack
        event, cohort = data["event"], data["cohort"]
        if (
            event not in EVENTS
            or cohort not in COHORTS
            or not isinstance(data["day_id"], str)
        ):
            return ack
        visitor = UUID(data["day_id"])
        if visitor.version == 4 and str(visitor) == data["day_id"]:
            await run_in_threadpool(
                usage.record, datetime.now(UTC).date(), visitor, event, cohort
            )
    except (ValueError, TypeError):
        return ack
    except OSError:
        return Response(status_code=503)
    return ack
