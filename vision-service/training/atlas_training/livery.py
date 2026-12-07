"""Turkish livery check on a vehicle crop (S4PT-69).

Turkish emergency ambulances are white with red strips; yellow is not part of the livery.
A crop whose centre is strongly yellow (taxis, school buses, yellow vans) is therefore not
an ambulance, whatever the classifier says. Only daytime crops are gated: under sodium
street lights a white ambulance looks yellow. On the development tracks (RESEARCH.md,
07.12.2026) a 10 % yellow share in a crop with under 10 % dark pixels removed every
yellow-taxi track and no ambulance track (without the dark condition: 3 of 351 lost).
"""

from __future__ import annotations

import cv2
import numpy as np

YELLOW_GATE = 0.10
DARK_LIMIT = 0.10  # gate only crops with fewer dark pixels (V < 60) than this: daylight


def yellow_share(crop: np.ndarray) -> float:
    """Share of strongly yellow pixels (HSV hue 18-35, saturation >= 110, value >= 90) in
    the centre 60 % of a BGR crop."""
    h, w = crop.shape[:2]
    centre = crop[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    if centre.size == 0:
        return 0.0
    hsv = cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yellow = (hue >= 18) & (hue <= 35) & (sat >= 110) & (val >= 90)
    return float(yellow.mean())


def dark_share(crop: np.ndarray) -> float:
    """Share of dark pixels (HSV value < 60) in the centre 60 % of a BGR crop."""
    h, w = crop.shape[:2]
    centre = crop[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
    if centre.size == 0:
        return 0.0
    return float((cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)[..., 2] < 60).mean())


def not_turkish(crop: np.ndarray, limit: float = YELLOW_GATE) -> bool:
    """True for a daylight crop too yellow for a Turkish ambulance."""
    return yellow_share(crop) > limit and dark_share(crop) < DARK_LIMIT


def gate(p: float, crop: np.ndarray, limit: float = YELLOW_GATE) -> float:
    """p(ambulance), set to 0 when the crop is too yellow for a Turkish ambulance."""
    return 0.0 if not_turkish(crop, limit) else p
