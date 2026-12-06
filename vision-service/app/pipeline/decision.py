"""Track decision of S4PT-52: mean p(ambulance) over the track, one alarm per place."""

from dataclasses import dataclass

from app.pipeline.models import TrackedVehicle
from app.pipeline.settings import PipelineSettings

# A track that was not seen for this long is forgotten (ByteTrack never reuses an id
# within a run, so nothing is lost), which keeps the memory of a long run constant.
FORGET_AFTER_S = 120.0


@dataclass(frozen=True)
class Confirmation:
    """A track that has just met the rule."""

    track_id: int
    confidence: float  # mean p(ambulance) of the track so far


# Implements: FR-06 rev 1
class TrackDecider:
    """One per camera. `update` is called for every processed frame.

    A track is an ambulance when it has at least `min_frames` frames and the mean of its
    p(ambulance) is at least `threshold` (atlas_training.tracks.TrackVotes). A track that
    meets the rule where an earlier alarm was raised (centre within `place_radius` box
    widths, similar width) in the last `place_window_s` seconds is held back while it
    stays there, and confirmed when it moves away (atlas_training.tracks.alarm_once_per_place,
    the rule of RESULTS.md). A parked ambulance under shop light is lost and found again by
    the tracker many times; without this rule every new track would be a new alarm.
    Each track is confirmed at most once.
    """

    def __init__(self, settings: PipelineSettings) -> None:
        self._s = settings
        self._total: dict[int, float] = {}
        self._count: dict[int, int] = {}
        self._seen: dict[int, float] = {}
        self._confirmed: set[int] = set()
        self._places: list[list[float]] = []  # [centre x, centre y, width, last time seen]
        self._last_cleanup = 0.0

    def update(
        self, now: float, vehicles: list[TrackedVehicle], scores: list[float]
    ) -> list[Confirmation]:
        for vehicle, p in zip(vehicles, scores, strict=True):
            tid = vehicle.track_id
            self._total[tid] = self._total.get(tid, 0.0) + p
            self._count[tid] = self._count.get(tid, 0) + 1
            self._seen[tid] = now

        confirmations = []
        for vehicle in vehicles:
            tid = vehicle.track_id
            mean = self._total[tid] / self._count[tid]
            if self._count[tid] < self._s.min_frames or mean < self._s.threshold:
                continue
            x1, y1, x2, y2 = vehicle.box
            place = self._find_place(now, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1)
            if place is not None:
                place[3] = now  # a vehicle that stays keeps its place alive
                if tid not in self._confirmed:
                    continue  # held back: the same place already raised an alarm
            elif tid not in self._confirmed:
                self._confirmed.add(tid)
                self._places.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, now])
                confirmations.append(Confirmation(tid, mean))
        self._cleanup(now)
        return confirmations

    def _find_place(self, now: float, cx: float, cy: float, width: float) -> list[float] | None:
        for place in self._places:
            px, py, pw, seen = place
            reference = max(pw, 1.0)
            near = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 <= self._s.place_radius * reference
            if now - seen <= self._s.place_window_s and 0.67 <= width / reference <= 1.5 and near:
                return place
        return None

    def _cleanup(self, now: float) -> None:
        if now - self._last_cleanup < FORGET_AFTER_S:
            return
        self._last_cleanup = now
        for tid in [t for t, seen in self._seen.items() if now - seen > FORGET_AFTER_S]:
            del self._total[tid], self._count[tid], self._seen[tid]
            self._confirmed.discard(tid)
        self._places = [p for p in self._places if now - p[3] <= self._s.place_window_s]
