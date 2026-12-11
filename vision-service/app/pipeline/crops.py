"""Square crop around a vehicle box, as the classifier of S4PT-52 was trained on."""

import numpy as np

from app.pipeline.models import Box


def square_crop(image: np.ndarray, box: Box, pad: float) -> np.ndarray:
    """Square crop around box (x1 y1 x2 y2) with pad x size added per side, edge-padded.

    Same as atlas_training.crops.square_crop: the service does not import the training
    package, which is not part of the image.
    """
    import cv2

    x1, y1, x2, y2 = (float(v) for v in box)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * pad)
    h, w = image.shape[:2]
    a, b = round(cx - side / 2), round(cy - side / 2)
    s = max(1, round(side))
    top, left = max(0, -b), max(0, -a)
    bottom, right = max(0, b + s - h), max(0, a + s - w)
    inside = image[max(0, b) : min(h, b + s), max(0, a) : min(w, a + s)]
    if not (top or bottom or left or right):
        return inside
    return cv2.copyMakeBorder(inside, top, bottom, left, right, cv2.BORDER_REPLICATE)
