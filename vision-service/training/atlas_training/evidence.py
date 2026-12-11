"""Track decision as a sequential test of evidence (S4PT-69 design, 08.12.2026).

Why: at CCTV resolution one crop is weak evidence, and how weak depends on how large the
vehicle is and on day or night. The mean-p rule (mean p >= 0.7 over >= 5 frames) treats a
40 px night crop like a 200 px day crop, and a few clear frames of a partly hidden
ambulance are averaged away by the unclear ones.

Rule: Wald's sequential probability ratio test (SPRT, 1945) over the track. Each crop adds
the log likelihood ratio log P(score | ambulance) / P(score | other), read from tables
calibrated on development tracks per (size bin, light) cell. The track alarms when the sum
reaches A = log((1 - beta) / alpha) and is dropped when it falls below
B = log(beta / (1 - alpha)). alpha (false alarm per track) and beta (miss per track) are
then the operating targets, so NFR-04/05 become parameters instead of a tuned threshold.

Neighbouring frames are not independent (same view, same blur), which would make the
test overconfident. Two guards: one vote per `spacing` seconds, and each vote is
clipped to +-`cap` so no single frame decides.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SIZE_BINS = (0, 48, 96, 10_000)       # crop side in pixels before resizing to 224
SCORE_BINS = np.linspace(0.0, 1.0, 11)


def size_bin(side: float) -> int:
    return int(np.searchsorted(SIZE_BINS, side, side="right") - 1)


@dataclass
class Calibration:
    """llr[light][size][score bin]: log P(bin | ambulance) - log P(bin | other)."""
    llr: dict

    @staticmethod
    def fit(samples: list[tuple[float, float, bool, bool]], smoothing: float = 1.0) -> "Calibration":
        """samples: (score, side, night, is_ambulance) per crop of development tracks."""
        llr = {}
        for night in (False, True):
            llr[night] = {}
            for s in range(len(SIZE_BINS) - 1):
                amb = np.full(len(SCORE_BINS) - 1, smoothing)
                oth = np.full(len(SCORE_BINS) - 1, smoothing)
                for p, side, n, y in samples:
                    if n != night or size_bin(side) != s:
                        continue
                    k = min(int(p * (len(SCORE_BINS) - 1)), len(SCORE_BINS) - 2)
                    (amb if y else oth)[k] += 1
                llr[night][s] = np.log(amb / amb.sum()) - np.log(oth / oth.sum())
        return Calibration(llr)

    def vote(self, p: float, side: float, night: bool) -> float:
        k = min(int(p * (len(SCORE_BINS) - 1)), len(SCORE_BINS) - 2)
        return float(self.llr[night][size_bin(side)][k])


def sprt(times: list[float], scores: list[float], sides: list[float], night: bool, cal: Calibration,
         alpha: float = 0.01, beta: float = 0.1, spacing: float = 0.4, cap: float = 2.0) -> tuple[str, float | None]:
    """('ambulance' | 'other' | 'undecided', time of the decision)."""
    upper, lower = np.log((1 - beta) / alpha), np.log(beta / (1 - alpha))
    total, last = 0.0, -np.inf
    for t, p, side in zip(times, scores, sides, strict=True):
        if t - last < spacing:
            continue
        last = t
        total += float(np.clip(cal.vote(p, side, night), -cap, cap))
        if total >= upper:
            return "ambulance", t
        if total <= lower:
            return "other", t
    return "undecided", None
