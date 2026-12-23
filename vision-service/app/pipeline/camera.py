"""The pipeline of one camera: frame -> vehicles -> p(ambulance) -> track decision -> beacon
(FR-07) -> event (FR-08); the tracked vehicles also give the traffic density (I3b)."""

import logging
from collections.abc import Callable
from typing import Any

from app.ingest.models import CountLine, Frame
from app.pipeline.beacon import BeaconVote
from app.pipeline.decision import FORGET_AFTER_S, TrackDecider
from app.pipeline.density import DensityCounter
from app.pipeline.events import check_camera_id, emergency_vehicle_event
from app.pipeline.models import BeaconClassifier, CropClassifier, TrackedVehicle, VehicleTracker
from app.pipeline.rate import RateController
from app.pipeline.settings import PipelineSettings

logger = logging.getLogger(__name__)


# Implements: FR-06 rev 1, FR-07 rev 1, FR-08 rev 1
class CameraPipeline:
    """Needs its own tracker, because a tracker keeps the tracks of one camera.

    With a beacon classifier (stage S5), an ambulance track gives an event only while its
    beacons are on (FR-08): a confirmed track whose beacons are off waits, and gives its
    event in the first frame in which they are on, as long as the track lives. Without a
    beacon classifier every confirmed track gives an event with beacon_confidence null
    (FR-08 not applied; the service warns at start).
    """

    def __init__(
        self,
        camera_id: str,
        tracker: VehicleTracker,
        classifier: CropClassifier,
        settings: PipelineSettings | None = None,
        *,
        run_id: str,
        beacon: BeaconClassifier | None = None,
        count_line: CountLine | None = None,
    ) -> None:
        check_camera_id(camera_id)
        self._camera_id = camera_id
        self._tracker, self._classifier, self._beacon = tracker, classifier, beacon
        self._settings = settings or PipelineSettings()
        self._rate = RateController(self._settings)
        self._decider = TrackDecider(self._settings)
        s = self._settings
        self._vote = BeaconVote(s.beacon_level, s.beacon_share, s.beacon_min_frames, s.beacon_last)
        self._beacon_seen: dict[int, float] = {}  # track -> last time it was scored
        self._waiting: dict[int, float] = {}  # confirmed, beacons off: track -> mean p(ambulance)
        self._last_cleanup = 0.0
        self._run_id = run_id
        self._density = DensityCounter(camera_id, count_line=count_line)
        self.frames_seen = 0
        self.frames_processed = 0
        # I3b messages of the intervals that ended with the last frame (S4PT-81).
        self.last_density: list[dict[str, Any]] = []
        # Tracks confirmed by the last frame (none when it was skipped), before the beacon
        # check (FR-08): lets an evaluation count the alarms with and without the beacon
        # check in one run.
        self.last_confirmations: list[Any] = []

    def process(self, frame: Frame) -> list[dict[str, Any]]:
        """The events confirmed by this frame (usually none)."""
        self.frames_seen += 1
        self.last_confirmations = []
        self.last_density = []
        now = frame.timestamp.timestamp()
        if not self._rate.due(now):
            return []
        self.frames_processed += 1
        vehicles = self._tracker.track(frame.image)
        height, width = frame.image.shape[:2]
        self.last_density = self._density.update(frame.timestamp, vehicles, (width, height))
        scores = self._classifier.ambulance_scores(frame.image, [v.box for v in vehicles])
        self._rate.note_scores(now, max(scores, default=0.0))
        confirmations = self._decider.update(now, vehicles, scores)
        self.last_confirmations = list(confirmations)
        if self._beacon is None:
            return [self._event(frame, c.track_id, c.confidence, None) for c in confirmations]

        self._score_beacons(frame, now, vehicles, scores)
        for c in confirmations:
            self._waiting[c.track_id] = c.confidence
        events = []
        in_view = {v.track_id for v in vehicles}
        for tid in [t for t in self._waiting if t in in_view and self._vote.active(t)]:
            events.append(
                self._event(frame, tid, self._waiting.pop(tid), self._vote.confidence(tid))
            )
        for c in confirmations:
            if c.track_id in self._waiting:
                logger.info(
                    "Camera %s: ambulance track %s waits, beacons not on (FR-08)",
                    self._camera_id,
                    c.track_id,
                )
        self._cleanup(now)
        return events

    def flush_density(self) -> list[dict[str, Any]]:
        """The I3b message of the interval that was still open when the camera stopped."""
        return self._density.flush()

    def _score_beacons(
        self, frame: Frame, now: float, vehicles: list[TrackedVehicle], scores: list[float]
    ) -> None:
        assert self._beacon is not None
        chosen = [
            v
            for v, p in zip(vehicles, scores, strict=True)
            if p >= self._settings.candidate_score or self._vote.knows(v.track_id)
        ]
        if not chosen:
            return
        beacon_scores = self._beacon.beacon_scores(frame.image, [v.box for v in chosen])
        for v, b in zip(chosen, beacon_scores, strict=True):
            self._vote.update(v.track_id, b)
            self._beacon_seen[v.track_id] = now

    def _event(
        self, frame: Frame, track_id: int, confidence: float, beacon_confidence: float | None
    ) -> dict[str, Any]:
        return emergency_vehicle_event(
            camera_id=self._camera_id,
            run_id=self._run_id,
            tracker_id=track_id,
            ts=frame.timestamp,
            confidence=confidence,
            beacon_confidence=beacon_confidence,
        )

    def _cleanup(self, now: float) -> None:
        if now - self._last_cleanup < FORGET_AFTER_S:
            return
        self._last_cleanup = now
        for tid in [t for t, seen in self._beacon_seen.items() if now - seen > FORGET_AFTER_S]:
            del self._beacon_seen[tid]
            self._vote.forget(tid)
            self._waiting.pop(tid, None)


PipelineFactory = Callable[[str], CameraPipeline]
