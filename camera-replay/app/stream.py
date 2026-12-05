"""Serve the frames of recorded clips as an MJPEG stream, like a real camera (I1).

The stream is `multipart/x-mixed-replace`, the format of the İZUM cameras, so the stream
reader of the vision service opens it like any other MJPEG camera. Each part carries the
JPEG image and two extra header lines that OpenCV ignores but an HTTP client can read:

    X-Frame-Index   number of the frame in this stream, counted from 0
    X-Sent-At       UTC time at which the frame was handed to the network layer
"""

import logging
import math
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from app.clips import Camera
from app.framelog import FrameLog, utc_text

logger = logging.getLogger(__name__)

BOUNDARY = "frame"
MEDIA_TYPE = f"multipart/x-mixed-replace; boundary={BOUNDARY}"
DEFAULT_FPS = 25.0  # used when a clip does not report its frame rate
JPEG_QUALITY = 90


def _clip_fps(capture: cv2.VideoCapture) -> float:
    fps = capture.get(cv2.CAP_PROP_FPS)
    return DEFAULT_FPS if not fps or math.isnan(fps) or fps <= 0 else fps


def decoded_frames(
    clips: tuple[Path, ...], *, loop: bool
) -> Iterator[tuple[Path, int, float, np.ndarray]]:
    """Yield (clip, frame number in the clip, frame rate of the clip, image).

    The clips are played in order. With `loop` the first clip follows the last one, as a
    camera never ends. The frames depend only on the clip files, never on the time, so
    playing the same clips twice gives the same frames in the same order.
    """
    while True:
        frames_in_pass = 0
        for clip in clips:
            capture = cv2.VideoCapture(str(clip))
            try:
                if not capture.isOpened():
                    logger.warning("Cannot open clip %s", clip.name)
                    continue
                fps = _clip_fps(capture)
                number = 0
                while True:
                    ok, image = capture.read()
                    if not ok or image is None:
                        break
                    yield clip, number, fps, image
                    number += 1
                    frames_in_pass += 1
            finally:
                capture.release()
        if not loop or frames_in_pass == 0:  # no frame at all: stop instead of spinning
            return


def mjpeg_parts(
    camera: Camera,
    *,
    stream_id: str,
    loop: bool = True,
    frame_log: FrameLog | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Iterator[bytes]:
    """Yield the parts of the multipart stream of `camera`, one per frame, in real time.

    Each frame is due 1/fps after the previous one. When the service runs late it does not
    send a burst to catch up (the same rule as the replay of a file in the stream reader).
    """
    next_due = clock()
    sent = 0
    for clip, number, fps, image in decoded_frames(camera.clips, loop=loop):
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            logger.warning("Cannot encode frame %d of %s", number, clip.name)
            continue

        current = clock()
        if next_due > current:
            sleep(next_due - current)
        next_due = max(next_due, current) + 1.0 / fps

        sent_at = utc_text(now())
        payload = jpeg.tobytes()
        if frame_log is not None:
            frame_log.write(stream_id, camera.camera_id, sent, clip.name, number, sent_at)
        header = (
            f"--{BOUNDARY}\r\n"
            f"Content-Type: image/jpeg\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"X-Frame-Index: {sent}\r\n"
            f"X-Sent-At: {sent_at}\r\n\r\n"
        )
        yield header.encode("ascii") + payload + b"\r\n"
        sent += 1
