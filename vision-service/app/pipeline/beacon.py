"""Stage S5: are the beacons of an ambulance track on? (FR-07)

A per-frame classifier (beacon_v2_crop, YOLO11s-cls on the 224 px padded vehicle crop)
gives p(beacon on) for each frame of a track; the track is decided by a vote over its last
frames (Fan et al., arXiv 2212.13696). A vote and not a flash frequency, because a flashing
beacon is dark in some frames and the pilot cameras give only 1-12 frames/s, too few to
measure a 1-4 Hz flash (S4PT-68, vision-service/training/RESEARCH.md).

The values were chosen on development data only and then scored once on the held-out
beacon labels of test4 + test5 (S4PT-68 Confluence page): on the tracks the ambulance
classifier accepts, at 5 frames/s, precision 0.91 and recall 0.72.
"""

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class BeaconVote:
    """Vote of per-frame beacon scores per track."""

    level: float = 0.7  # a frame counts as "beacon lit" at p >= level
    share: float = 0.2  # a track is active when more than `share` of its recent frames are lit
    min_frames: int = 3  # no decision before this many frames of the track
    last: int = 25  # frames of the track that vote
    _scores: dict[int, deque[float]] = field(default_factory=dict)

    def update(self, track_id: int, p: float) -> float | None:
        """Adds the score of one frame; returns the beacon confidence of the track."""
        scores = self._scores.setdefault(track_id, deque(maxlen=self.last))
        scores.append(float(p))
        return self.confidence(track_id)

    def confidence(self, track_id: int) -> float | None:
        """Share of lit frames among the last `last` frames of the track, or None while
        fewer than `min_frames` frames have been scored."""
        scores = self._scores.get(track_id)
        if not scores or len(scores) < self.min_frames:
            return None
        return sum(s >= self.level for s in scores) / len(scores)

    def active(self, track_id: int) -> bool:
        """FR-07: the beacons of the track are on."""
        c = self.confidence(track_id)
        return c is not None and c > self.share

    def knows(self, track_id: int) -> bool:
        return track_id in self._scores

    def forget(self, track_id: int) -> None:
        """Drops a track that has ended."""
        self._scores.pop(track_id, None)


def beacon_of(models: Any) -> Any:
    """The beacon classifier of a model set, or None with a warning (FR-08 not applied).

    Model sets without a `beacon()` method (test fakes, older sets) count as having none.
    """
    beacon = getattr(models, "beacon", lambda: None)()
    if beacon is None:
        logger.warning(
            "No beacon classifier (beacon-classifier.pt): ambulance events are sent without "
            "the beacon check, with beacon_confidence null (FR-07 and FR-08 not applied)"
        )
    return beacon
