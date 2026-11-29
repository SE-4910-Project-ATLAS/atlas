import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x, y, width, height in pixels

# Size of the pixel blocks a region is reduced to. Pixelation is used instead of a
# Gaussian blur because blurred text can sometimes be partly restored.
PIXEL_BLOCK = 8


def blur_regions(image: np.ndarray, boxes: list[Box], padding: float = 0.15) -> np.ndarray:
    """Return a copy of `image` with every box pixelated.

    Each box is enlarged by `padding` (a share of its width and height on every side)
    and clipped to the image. The input image is not changed.
    """
    result = image.copy()
    height, width = image.shape[:2]
    for x, y, w, h in boxes:
        pad_x, pad_y = round(w * padding), round(h * padding)
        x0, y0 = max(x - pad_x, 0), max(y - pad_y, 0)
        x1, y1 = min(x + w + pad_x, width), min(y + h + pad_y, height)
        if x1 <= x0 or y1 <= y0:
            continue
        region = result[y0:y1, x0:x1]
        small = cv2.resize(
            region,
            (max((x1 - x0) // PIXEL_BLOCK, 1), max((y1 - y0) // PIXEL_BLOCK, 1)),
            interpolation=cv2.INTER_AREA,
        )
        result[y0:y1, x0:x1] = cv2.resize(
            small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST
        )
    return result
