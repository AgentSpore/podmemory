import logging
import re

from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, Response
from starlette.middleware.base import RequestResponseEndpoint
from pathlib import Path

from .api.analyze import router as analyze_router
from .api.search import router as search_router
from .api.usage import router as usage_router
from .services import readiness


class _MaskVideoId(logging.Filter):
    """The access log line carries the path, and this path names the visitor's video."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) > 2:
            path = re.sub(r"(/api/youtube-audio/).+", r"\1***", str(args[2]))
            record.args = (*args[:2], path, *args[3:])
        return True


logging.getLogger("uvicorn.access").addFilter(_MaskVideoId())

app = FastAPI(title="PodMemory", version="0.1.0")
app.include_router(analyze_router)
app.include_router(usage_router)

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


app.include_router(search_router)


@app.middleware("http")
async def index_public_only(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    response = await call_next(request)
    if request.url.path not in {"/", "/robots.txt", "/sitemap.xml"}:
        response.headers["X-Robots-Tag"] = "noindex"
    return response


@app.get("/health")
async def health():
    return {"status": "ok", "app": "PodMemory", "version": "0.1.0"}


@app.get("/ready")
async def ready() -> JSONResponse:
    """Unlike /health, says whether the providers can produce a result."""
    passed = await readiness.monitor.ready()
    return JSONResponse({"ready": passed}, status_code=200 if passed else 503)
