from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from app.pipeline.service import start_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.runner = start_pipeline()
    try:
        yield
    finally:
        if app.state.runner is not None:
            app.state.runner.stop()
            app.state.runner.wait(30)


app = FastAPI(title="ATLAS Vision Service", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check used by Docker Compose."""
    return {"status": "ok", "service": "vision-service"}


@app.get("/pipeline")
def pipeline() -> dict[str, Any]:
    """Frames read and processed, events published and errors of every camera."""
    runner = getattr(app.state, "runner", None)
    if runner is None:
        return {"enabled": False, "cameras": []}
    return {
        "enabled": True,
        "cameras": [
            {
                "camera_id": s.camera_id,
                "frames_seen": s.frames_seen,
                "frames_processed": s.frames_processed,
                "processed_fps": round(s.processed_fps, 2),
                "events": s.events,
                "errors": s.errors,
            }
            for s in runner.stats
        ],
    }
