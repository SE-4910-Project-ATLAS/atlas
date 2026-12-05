"""Camera replay: recorded clips served as live camera streams (S4PT-64).

    GET /health                  liveness check used by Docker Compose
    GET /cameras                 the cameras found in the clip folder
    GET /cameras/<id>.mjpg       the MJPEG stream of one camera (`?loop=false`: play once)

Every connection starts at the first frame of the first clip and plays in real time, so a
stream reader sees the same frames in the same order every time. Stream addresses of
real cameras are never used here; the clips are the blurred recordings of S4PT-51.
"""

import itertools
import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from anyio import to_thread
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.clips import discover
from app.framelog import FrameLog
from app.stream import MEDIA_TYPE, mjpeg_parts

CLIPS_DIR_ENV = "REPLAY_CLIPS_DIR"
LOG_DIR_ENV = "REPLAY_LOG_DIR"
DEFAULT_CLIPS_DIR = "/clips"
MAX_STREAMS = 128  # every open stream waits for its next frame in one worker thread

logger = logging.getLogger(__name__)


def create_app(clips_dir: Path | None = None, log_dir: Path | None = None) -> FastAPI:
    """Without arguments the folders come from REPLAY_CLIPS_DIR and REPLAY_LOG_DIR.

    Without a log folder the sending times are not logged.
    """
    clips_root = clips_dir or Path(os.environ.get(CLIPS_DIR_ENV) or DEFAULT_CLIPS_DIR)
    if log_dir is None and os.environ.get(LOG_DIR_ENV):
        log_dir = Path(os.environ[LOG_DIR_ENV])

    stream_numbers = itertools.count(1)
    number_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        to_thread.current_default_thread_limiter().total_tokens = MAX_STREAMS
        frame_log = FrameLog.in_directory(log_dir)
        _app.state.frame_log = frame_log
        try:
            yield
        finally:
            frame_log.close()

    app = FastAPI(title="ATLAS Camera Replay", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str | int]:
        """Liveness check used by Docker Compose."""
        return {
            "status": "ok",
            "service": "camera-replay",
            "cameras": len(discover(clips_root)),
        }

    @app.get("/cameras")
    def list_cameras() -> list[dict[str, object]]:
        return [
            {"id": camera.camera_id, "clips": [clip.name for clip in camera.clips]}
            for camera in discover(clips_root).values()
        ]

    @app.get("/cameras/{camera_file}")
    def stream(camera_file: str, loop: bool = True) -> StreamingResponse:
        camera_id, _, suffix = camera_file.rpartition(".")
        camera = discover(clips_root).get(camera_id) if suffix == "mjpg" else None
        if camera is None:
            raise HTTPException(status_code=404, detail="Unknown camera")

        with number_lock:
            stream_id = f"s{next(stream_numbers)}"
        parts = mjpeg_parts(camera, stream_id=stream_id, loop=loop, frame_log=app.state.frame_log)
        return StreamingResponse(
            parts, media_type=MEDIA_TYPE, headers={"Cache-Control": "no-store"}
        )

    return app


app = create_app()
