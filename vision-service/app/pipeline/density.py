"""Traffic density of one camera (HLF-3, S4PT-81): I3b messages
(contracts/schemas/i3b-density.schema.json).

For each interval (60 s by default, aligned to the clock) the counter reports how many
vehicles were counted and how fast the tracked vehicles moved in the image:

- **Count (FR-09).** Every track of the vehicle tracker (FR-04) is counted once, in the
  interval in which it has been seen in `min_frames` processed frames. Short tracks (a
  wrong detection for one or two frames) are not counted. A track that is lost and found
  again gets a new id from the tracker and is counted again, so the count can be a little
  too high in heavy traffic; the manual counts of NFR-06 show by how much.
- **Relative speed.** For each track, the movement of its box centre between its first
  and its last processed frame of the interval, divided by its mean box height and by the
  time between the two frames: box heights per second. A far vehicle moves fewer pixels
  but its box is smaller too, so the value depends little on the distance to the camera.
  The mean over the tracks is reported. Using the first and the last frame, not every
  step, keeps the jitter of the boxes small; a vehicle that stands still gives about 0.
  Speeds in km/h (FR-05, FR-10) need a calibration of the camera and are null for now.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.pipeline.events import check_camera_id, utc_text
from app.pipeline.models import Box, TrackedVehicle

SCHEMA_VERSION = 1
DEFAULT_INTERVAL_S = 60  # NFR-07: at least one value every 60 s
MIN_FRAMES = 3  # processed frames before a track is counted
MIN_SPEED_SPAN_S = 0.5  # a track needs this much time in the interval for its speed
MAX_GAP_S = 2.0  # a longer pause between processed frames is not observed time
FORGET_AFTER_S = 30.0  # tracks not seen this long are forgotten


def _centre_and_height(box: Box) -> tuple[float, float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2, (y1 + y2) / 2, max(y2 - y1, 1.0)


@dataclass
class _Track:
    frames: int = 0
    counted: bool = False
    last_seen: float = 0.0


@dataclass
class _Path:
    """A track in the current interval: its first and last box centre, and its heights."""

    first_t: float
    first_x: float
    first_y: float
    last_t: float
    last_x: float
    last_y: float
    height_sum: float
    heights: int

    def speed(self) -> float | None:
        span = self.last_t - self.first_t
        if span < MIN_SPEED_SPAN_S:
            return None
        distance = math.hypot(self.last_x - self.first_x, self.last_y - self.first_y)
        return distance / (self.height_sum / self.heights) / span


# Implements: FR-09 rev 1, NFR-07 rev 1
class DensityCounter:
    """Call `update` with the tracked vehicles of every processed frame of one camera.

    `update` returns the I3b message of an interval as soon as the first frame of a later
    interval arrives; `flush` returns the message of the current interval when the camera
    stops. Intervals without any processed frame (camera offline) give no message.
    """

    def __init__(
        self, camera_id: str, interval_s: int = DEFAULT_INTERVAL_S, min_frames: int = MIN_FRAMES
    ) -> None:
        check_camera_id(camera_id)
        if interval_s < 1 or min_frames < 1:
            raise ValueError("interval_s and min_frames must be at least 1")
        self._camera_id = camera_id
        self._interval_s = interval_s
        self._min_frames = min_frames
        self._tracks: dict[int, _Track] = {}
        self._start: float | None = None  # start of the current interval (epoch seconds)
        self._last_frame: float | None = None
        self._observed = 0.0
        self._count = 0
        self._paths: dict[int, _Path] = {}

    def update(self, moment: datetime, vehicles: Sequence[TrackedVehicle]) -> list[dict[str, Any]]:
        now = moment.timestamp()
        start = math.floor(now / self._interval_s) * self._interval_s
        gap = None if self._last_frame is None else now - self._last_frame
        observed_gap = gap is not None and 0 < gap <= MAX_GAP_S
        finished = []
        if self._start is not None and start > self._start:
            if observed_gap:  # the part of the gap before the boundary
                self._observed += max(0.0, start - self._last_frame)
            finished = self.flush()
        if self._start is None:
            self._start = start
        if observed_gap:
            self._observed += min(gap, now - start)
        self._last_frame = now

        for vehicle in vehicles:
            track = self._tracks.setdefault(vehicle.track_id, _Track())
            track.frames += 1
            track.last_seen = now
            if not track.counted and track.frames >= self._min_frames:
                track.counted = True
                self._count += 1
            x, y, height = _centre_and_height(vehicle.box)
            path = self._paths.get(vehicle.track_id)
            if path is None:
                self._paths[vehicle.track_id] = _Path(now, x, y, now, x, y, height, 1)
            else:
                path.last_t, path.last_x, path.last_y = now, x, y
                path.height_sum += height
                path.heights += 1

        for track_id in [t for t, s in self._tracks.items() if now - s.last_seen > FORGET_AFTER_S]:
            del self._tracks[track_id]
        return finished

    def flush(self) -> list[dict[str, Any]]:
        """The message of the current interval (none if it had no processed frame)."""
        if self._start is None:
            return []
        speeds = [s for s in (p.speed() for p in self._paths.values()) if s is not None]
        message = {
            "schema_version": SCHEMA_VERSION,
            "camera_id": self._camera_id,
            "ts": utc_text(datetime.fromtimestamp(self._start + self._interval_s, UTC)),
            "interval_s": self._interval_s,
            "observed_s": round(min(self._observed, self._interval_s), 1),
            "vehicle_count": self._count,
            "relative_speed": round(sum(speeds) / len(speeds), 3) if speeds else None,
            "avg_speed_kmh": None,
            "congestion": None,
        }
        self._start = None
        self._observed = 0.0
        self._count = 0
        self._paths = {}
        return [message]
