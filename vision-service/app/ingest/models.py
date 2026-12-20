from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

import numpy as np


class SourceType(StrEnum):
    """Kinds of camera source the reader can open."""

    MJPEG = "mjpeg"  # Izum MJPEG streams
    HLS = "hls"  # IBB HLS streams
    FILE = "file"  # recorded video replayed at real-time speed


class CameraStatus(StrEnum):
    ONLINE = "online"
    OFFLINE = "offline"


# Two points (x, y), each a fraction of the image width and height (0 to 1).
type CountLine = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class CameraConfig:
    camera_id: str
    source_type: SourceType
    # Stream address, or the path of the video file. Never log this value:
    # stream addresses must not appear in logs or in Git.
    url: str
    # Counting line of the traffic density (S4PT-81): two points (x, y) as fractions of the
    # image width and height. A vehicle is counted when it crosses it. None: every track.
    count_line: CountLine | None = None


@dataclass(frozen=True)
class Frame:
    camera_id: str
    timestamp: datetime  # UTC time at which the frame was read
    image: np.ndarray  # BGR image, as returned by OpenCV
