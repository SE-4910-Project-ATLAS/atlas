"""Starts the pipeline inside the vision service, from environment variables."""

import logging
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from app.ingest.config import CAMERAS_FILE_ENV, load_cameras
from app.pipeline.beacon import beacon_of
from app.pipeline.camera import CameraPipeline
from app.pipeline.events import run_id_now
from app.pipeline.runner import PipelineRunner
from app.pipeline.settings import PipelineSettings
from app.pipeline.sink import DENSITY_STREAM, EventSink, RedisStreamSink, RetryingSink
from app.pipeline.status import StatusPublisher

logger = logging.getLogger(__name__)

MODELS_DIR_ENV = "ATLAS_MODELS_DIR"
DEVICE_ENV = "ATLAS_DEVICE"
REDIS_URL_ENV = "REDIS_URL"


def _real_models(models_dir: Path, settings: PipelineSettings, device: str | None) -> Any:
    from app.pipeline.ultralytics_models import UltralyticsModels

    return UltralyticsModels(models_dir, settings, device)


def start_pipeline(
    env: Mapping[str, str] | None = None,
    *,
    make_models: Callable[[Path, PipelineSettings, str | None], Any] = _real_models,
    sink: EventSink | None = None,
    status: StatusPublisher | None = None,
    density_sink: EventSink | None = None,
) -> PipelineRunner | None:
    """Start the cameras of the camera file, or return None if no camera file is set.

    A configured pipeline that cannot start (no Redis address, weights missing, camera id
    not allowed) raises, so that the container stops with the reason instead of running
    without detection. With Redis, the events go to `atlas:events` (I2), the camera status
    changes to `atlas:camera-status` (I3) and the traffic density to `atlas:density` (I3b);
    tests pass `sink` (and `status`, `density_sink`) instead.
    """
    env = os.environ if env is None else env
    if not env.get(CAMERAS_FILE_ENV):
        logger.info("%s is not set: the vision service runs without cameras", CAMERAS_FILE_ENV)
        return None

    cameras = load_cameras(env[CAMERAS_FILE_ENV])
    if sink is None:
        redis_url = env.get(REDIS_URL_ENV)
        if not redis_url:
            raise ValueError(f"{REDIS_URL_ENV} is not set: events cannot be published")
        sink = RetryingSink(RedisStreamSink.from_url(redis_url))
        status = StatusPublisher.from_url(redis_url)
        density_sink = RetryingSink(RedisStreamSink.from_url(redis_url, DENSITY_STREAM))

    settings = PipelineSettings()
    models = make_models(
        Path(env.get(MODELS_DIR_ENV) or "models"), settings, env.get(DEVICE_ENV) or None
    )
    run_id = run_id_now()
    beacon = beacon_of(models)

    count_lines = {c.camera_id: c.count_line for c in cameras}

    def make_pipeline(camera_id: str) -> CameraPipeline:
        return CameraPipeline(
            camera_id,
            models.tracker(),
            models.classifier(),
            settings,
            run_id=run_id,
            beacon=beacon,
            count_line=count_lines.get(camera_id),
        )

    runner = PipelineRunner(cameras, make_pipeline, sink, status=status, density_sink=density_sink)
    runner.start()
    logger.info("Pipeline started for %d camera(s)", len(cameras))
    return runner
