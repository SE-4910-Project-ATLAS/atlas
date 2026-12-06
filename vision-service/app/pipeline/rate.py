"""Variable processing rate (NFR-02)."""

from app.pipeline.settings import PipelineSettings

# A frame is taken when 90 % of the interval has passed, so that a stream whose frame
# interval does not divide the target interval exactly still gets the target rate.
_TOLERANCE = 0.9


# Implements: NFR-02 rev 1
class RateController:
    """Decides which frames of a stream are processed.

    Times are in seconds on any clock that runs with the stream (the frame timestamps).
    """

    def __init__(self, settings: PipelineSettings) -> None:
        self._settings = settings
        self._last: float | None = None
        self._fast_until = float("-inf")

    def due(self, now: float) -> bool:
        """True if the frame at `now` is processed. Call it for every frame."""
        fps = self._settings.candidate_fps if now <= self._fast_until else self._settings.base_fps
        if self._last is not None and now - self._last < _TOLERANCE / fps:
            return False
        self._last = now
        return True

    def note_scores(self, now: float, best_score: float) -> None:
        """Report the highest p(ambulance) of the processed frame: a candidate raises the rate."""
        if best_score >= self._settings.candidate_score:
            self._fast_until = now + self._settings.candidate_hold_s
