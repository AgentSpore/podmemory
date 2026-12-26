from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pathlib import Path

from .api.analyze import router as analyze_router
from .services import readiness

app = FastAPI(title="PodMemory", version="0.1.0")
app.include_router(analyze_router)

static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def index():
    return FileResponse(static_dir / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "app": "PodMemory", "version": "0.1.0"}


@app.get("/ready")
async def ready() -> JSONResponse:
    """Unlike /health, says whether the providers can produce a result."""
    passed = await readiness.monitor.ready()
    return JSONResponse({"ready": passed}, status_code=200 if passed else 503)
