"""Settings of the detection pipeline, with the values chosen in S4PT-52 (RESULTS.md, section 5)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineSettings:
    # Processing rate (NFR-02): 5 frames per second, 12.5 for `candidate_hold_s` seconds
    # while a vehicle with p(ambulance) >= `candidate_score` is in view.
    base_fps: float = 5.0
    candidate_fps: float = 12.5
    candidate_score: float = 0.3
    candidate_hold_s: float = 3.0
    # Track decision: mean p(ambulance) >= `threshold` over at least `min_frames` frames.
    min_frames: int = 5
    threshold: float = 0.7
    # At most one alarm per place: a track that meets the rule within `place_radius` box
    # widths of an earlier alarm in the last `place_window_s` seconds is held back.
    place_radius: float = 0.5
    place_window_s: float = 1800.0
    # Beacon vote (FR-07, S4PT-68): a frame is lit at p(beacon on) >= `beacon_level`; a
    # track's beacons are on when more than `beacon_share` of its last `beacon_last` scored
    # frames are lit, after at least `beacon_min_frames`. A track is scored from its first
    # frame with p(ambulance) >= `candidate_score` on, so the other traffic costs nothing.
    beacon_level: float = 0.7
    beacon_share: float = 0.2
    beacon_min_frames: int = 3
    beacon_last: int = 25
    # Livery gate (S4PT-69): p(ambulance) is set to 0 for a daylight crop whose centre is
    # more than this share strongly yellow (taxis); None turns the gate off.
    livery_gate: float | None = 0.10
    # Vehicle detector and crop classifier (the chain of atlas_training.tracks).
    det_conf: float = 0.1
    det_imgsz: int = 960
    crop_pad: float = 0.2
    crop_size: int = 224
