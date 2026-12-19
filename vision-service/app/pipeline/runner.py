"""Runs the pipeline of several cameras, one thread per camera."""

import logging
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from app.ingest.models import CameraConfig, CameraStatus
from app.ingest.reader import CameraReader
from app.pipeline.camera import CameraPipeline
from app.pipeline.sink import EventSink
from app.pipeline.status import StatusPublisher

logger = logging.getLogger(__name__)


@dataclass
class CameraStats:
    camera_id: str
    frames_seen: int = 0
    frames_processed: int = 0
    events: int = 0
    density: int = 0  # I3b messages
    errors: int = 0
    seconds: float = 0.0  # time between the first and the last frame

    @property
    def processed_fps(self) -> float:
        return self.frames_processed / self.seconds if self.seconds > 0 else 0.0


# Implements: NFR-02 rev 1
class PipelineRunner:
    def __init__(
        self,
        cameras: Iterable[CameraConfig],
        make_pipeline: Callable[[str], CameraPipeline],
        sink: EventSink,
        *,
        make_reader: Callable[..., Any] = CameraReader,
        status: StatusPublisher | None = None,
        density_sink: EventSink | None = None,
    ) -> None:
        self._cameras = list(cameras)
        self._make_pipeline, self._sink, self._make_reader = make_pipeline, sink, make_reader
        self._status = status  # publishes the camera status changes (I3), if given
        self._density_sink = density_sink  # gets the traffic density (I3b), if given
        self._readers: list[Any] = []
        self._threads: list[threading.Thread] = []
        self._stats = {c.camera_id: CameraStats(c.camera_id) for c in self._cameras}

    @property
    def stats(self) -> list[CameraStats]:
        return list(self._stats.values())

    def start(self) -> None:
        if self._status is not None:
            self._status.start()
        for camera in self._cameras:
            # Build the pipeline here so that a missing weights file stops the start.
            pipeline = self._make_pipeline(camera.camera_id)
            reader = self._make_reader(camera, on_status=self._status_changed)
            self._readers.append(reader)
            thread = threading.Thread(
                target=self._run, args=(camera, pipeline, reader), name=f"camera-{camera.camera_id}"
            )
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        for reader in self._readers:
            reader.stop()

    @property
    def ended(self) -> list[str]:
        """Ids of the cameras whose thread has finished."""
        return [t.name.removeprefix("camera-") for t in self._threads if not t.is_alive()]

    def wait(self, timeout: float | None = None) -> bool:
        """Wait until every camera has finished (recorded files end); False on timeout."""
        deadline = None if timeout is None else time.monotonic() + timeout
        for thread in self._threads:
            thread.join(None if deadline is None else max(0.0, deadline - time.monotonic()))
        if any(t.is_alive() for t in self._threads):
            return False
        if self._status is not None:
            self._status.stop()  # send what is still waiting, then end its thread
        return True

    def _status_changed(self, camera_id: str, status: CameraStatus) -> None:
        logger.info("Camera %s: %s", camera_id, status.value)
        if self._status is not None:
            self._status.report(camera_id, status)

    def _run(self, camera: CameraConfig, pipeline: CameraPipeline, reader: Any) -> None:
        stats = self._stats[camera.camera_id]
        first: float | None = None
        for frame in reader.frames():
            moment = frame.timestamp.timestamp()
            first = moment if first is None else first
            stats.seconds = moment - first
            try:
                events = pipeline.process(frame)
            except Exception as error:  # a bad frame must not stop the camera
                stats.errors += 1
                logger.warning(
                    "Camera %s: frame failed (%s)", camera.camera_id, type(error).__name__
                )
                # An interval that ended with this frame is still complete.
                self._publish_density(stats, pipeline.last_density)
                continue
            stats.frames_seen, stats.frames_processed = (
                pipeline.frames_seen,
                pipeline.frames_processed,
            )
            for event in events:
                self._sink.publish(event)
                stats.events += 1
                logger.info("Camera %s: ambulance event %s", camera.camera_id, event["event_id"])
            self._publish_density(stats, pipeline.last_density)
        # The stream or the file ended: the interval that was still open (S4PT-81).
        self._publish_density(stats, pipeline.flush_density())

    # Implements: NFR-07 rev 1
    def _publish_density(self, stats: CameraStats, messages: list[dict[str, Any]]) -> None:
        if self._density_sink is None:
            return
        for message in messages:
            self._density_sink.publish(message)
            stats.density += 1
