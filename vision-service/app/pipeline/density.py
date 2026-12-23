"""Traffic density of one camera (HLF-3, S4PT-81): I3b messages
(contracts/schemas/i3b-density.schema.json).

For each interval (60 s by default, aligned to the clock) the counter reports how many
vehicles were counted and how fast the tracked vehicles moved in the image:

- **Count (FR-09).** With a counting line (`count_line` of the camera, across the road
  segment), a track is counted once, in the interval in which the bottom centre of its box
  crosses the line between two processed frames, in either direction. Parked vehicles,
  side roads and car parks next to the line are not counted, and a track that is lost and
  found again with a new id is not counted again unless it crosses the line again.
  Without a line, every track of the vehicle tracker (FR-04) is counted once, in the
  interval in which it has been seen in `min_frames` processed frames (short tracks of one
  or two frames are not counted). That counts everything in view, parked vehicles and new
  ids of the same vehicle too, far more than pass by (README, "Traffic density"), so a
  camera used for the density needs a line.
- **Relative speed.** For each track (with a counting line: each track counted by it), the
  movement of its box centre between its first and its last processed frame of the
  interval, divided by its mean box height and by the time between the two frames: box
  heights per second. A far vehicle moves fewer pixels but its box is smaller too, so the
  value depends little on the distance to the camera. The mean over the tracks is
  reported. Using the first and the last frame, not every step, keeps the jitter of the
  boxes small; a vehicle that stands still gives about 0.
  Speeds in km/h (FR-05, FR-10) need a calibration of the camera and are null for now.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from app.ingest.models import CountLine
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


type Point = tuple[float, float]


@dataclass
class _Track:
    frames: int = 0
    counted: bool = False
    last_seen: float = 0.0
    last_point: Point | None = None  # bottom centre of the box in the last frame


def _bottom_centre(box: Box) -> Point:
    x1, _, x2, y2 = box
    return (x1 + x2) / 2, y2


def _side(a: Point, b: Point, p: Point) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def crosses(a: Point, b: Point, p: Point, q: Point) -> bool:
    """Whether the movement p -> q crosses the line segment a-b."""
    d1, d2 = _side(a, b, p), _side(a, b, q)
    d3, d4 = _side(p, q, a), _side(p, q, b)
    return ((d1 < 0 < d2) or (d2 < 0 < d1) or (d2 == 0 and d1 != 0)) and d3 * d4 <= 0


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
        self,
        camera_id: str,
        interval_s: int = DEFAULT_INTERVAL_S,
        min_frames: int = MIN_FRAMES,
        count_line: CountLine | None = None,
    ) -> None:
        check_camera_id(camera_id)
        if interval_s < 1 or min_frames < 1:
            raise ValueError("interval_s and min_frames must be at least 1")
        self._camera_id = camera_id
        self._interval_s = interval_s
        self._min_frames = min_frames
        self._count_line = count_line  # fractions of the image; None: count every track
        self._tracks: dict[int, _Track] = {}
        self._start: float | None = None  # start of the current interval (epoch seconds)
        self._last_frame: float | None = None
        self._observed = 0.0
        self._count = 0
        self._paths: dict[int, _Path] = {}
        self._counted_now: set[int] = set()  # tracks counted in the current interval

    def update(
        self,
        moment: datetime,
        vehicles: Sequence[TrackedVehicle],
        frame_size: tuple[int, int] | None = None,
    ) -> list[dict[str, Any]]:
        """`frame_size` (width, height) is needed when the camera has a counting line."""
        now = moment.timestamp()
        line = self._line_in_pixels(frame_size)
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
            point = _bottom_centre(vehicle.box)
            if line is None:
                counts = track.frames >= self._min_frames
            else:
                last, track.last_point = track.last_point, point
                counts = last is not None and crosses(line[0], line[1], last, point)
            if not track.counted and counts:
                track.counted = True
                self._count += 1
                self._counted_now.add(vehicle.track_id)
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

    def _line_in_pixels(self, frame_size: tuple[int, int] | None) -> tuple[Point, Point] | None:
        if self._count_line is None:
            return None
        if frame_size is None:
            raise ValueError("a counting line needs the frame size")
        width, height = frame_size
        (x1, y1), (x2, y2) = self._count_line
        return (x1 * width, y1 * height), (x2 * width, y2 * height)

    def flush(self) -> list[dict[str, Any]]:
        """The message of the current interval (none if it had no processed frame)."""
        if self._start is None:
            return []
        paths = self._paths.items()
        if self._count_line is not None:  # only the vehicles on the counted road segment
            counted = self._counted_now | {t for t, s in self._tracks.items() if s.counted}
            paths = [(t, p) for t, p in paths if t in counted]
        speeds = [s for s in (p.speed() for _, p in paths) if s is not None]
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
        self._counted_now = set()
        return [message]
