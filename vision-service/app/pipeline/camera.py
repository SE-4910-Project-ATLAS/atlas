"""The pipeline of one camera: frame -> vehicles -> p(ambulance) -> track decision -> event."""

import logging
from collections.abc import Callable
from typing import Any

from app.ingest.models import Frame
from app.pipeline.decision import TrackDecider
from app.pipeline.events import check_camera_id, emergency_vehicle_event
from app.pipeline.models import CropClassifier, VehicleTracker
from app.pipeline.rate import RateController
from app.pipeline.settings import PipelineSettings

logger = logging.getLogger(__name__)


# Implements: FR-06 rev 1
class CameraPipeline:
    """Needs its own tracker, because a tracker keeps the tracks of one camera."""

    def __init__(
        self,
        camera_id: str,
        tracker: VehicleTracker,
        classifier: CropClassifier,
        settings: PipelineSettings | None = None,
        *,
        run_id: str,
    ) -> None:
        check_camera_id(camera_id)
        self._camera_id = camera_id
        self._tracker, self._classifier = tracker, classifier
        self._settings = settings or PipelineSettings()
        self._rate = RateController(self._settings)
        self._decider = TrackDecider(self._settings)
        self._run_id = run_id
        self.frames_seen = 0
        self.frames_processed = 0

    def process(self, frame: Frame) -> list[dict[str, Any]]:
        """The events confirmed by this frame (usually none)."""
        self.frames_seen += 1
        now = frame.timestamp.timestamp()
        if not self._rate.due(now):
            return []
        self.frames_processed += 1
        vehicles = self._tracker.track(frame.image)
        scores = self._classifier.ambulance_scores(frame.image, [v.box for v in vehicles])
        self._rate.note_scores(now, max(scores, default=0.0))
        confirmations = self._decider.update(now, vehicles, scores)
        return [
            emergency_vehicle_event(
                camera_id=self._camera_id,
                run_id=self._run_id,
                tracker_id=c.track_id,
                ts=frame.timestamp,
                confidence=c.confidence,
            )
            for c in confirmations
        ]


PipelineFactory = Callable[[str], CameraPipeline]
