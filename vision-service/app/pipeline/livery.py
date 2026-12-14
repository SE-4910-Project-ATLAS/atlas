"""Turkish livery check on a vehicle crop (S4PT-69, used by the chosen system since v5u).

Turkish emergency ambulances are white with red strips; yellow is not part of the livery.
A crop whose centre is strongly yellow (taxis, school buses, yellow vans) is therefore not
an ambulance, whatever the classifier says. Only daylight crops are gated: under sodium
street lights a white ambulance looks yellow. On the development tracks a 10 % yellow
share in a crop with under 10 % dark pixels removed every yellow-taxi track and no
ambulance track (training/RESULTS.md, section 6.5).

Same rule as atlas_training.livery: the service does not import the training package.
"""

import numpy as np

YELLOW_GATE = 0.10
DARK_LIMIT = 0.10  # gate only crops with fewer dark pixels (V < 60) than this: daylight


def _centre_hsv(crop: np.ndarray) -> np.ndarray | None:
    import cv2

    h, w = crop.shape[:2]
    centre = crop[int(h * 0.2) : int(h * 0.8), int(w * 0.2) : int(w * 0.8)]
    if centre.size == 0:
        return None
    return cv2.cvtColor(centre, cv2.COLOR_BGR2HSV)


def not_turkish(crop: np.ndarray, limit: float = YELLOW_GATE) -> bool:
    """True for a daylight crop too yellow for a Turkish ambulance: more than `limit` of
    the centre 60 % strongly yellow (hue 18-35, saturation >= 110, value >= 90) and fewer
    than 10 % dark pixels (value < 60)."""
    hsv = _centre_hsv(crop)
    if hsv is None:
        return False
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yellow = float(((hue >= 18) & (hue <= 35) & (sat >= 110) & (val >= 90)).mean())
    dark = float((val < 60).mean())
    return yellow > limit and dark < DARK_LIMIT
