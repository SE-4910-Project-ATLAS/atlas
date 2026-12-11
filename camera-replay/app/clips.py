"""Find the cameras that can be replayed in the clip folder.

The folder is read on every request, so a clip that is copied into it can be used
without restarting the service. Clips are recorded video files (S4PT-51) and stay
outside Git; this module only reads their names.

Layout of the clip folder:

    <id>.mp4          one clip: the camera `<id>`
    <id>/             a folder: the camera `<id>`, its clips are played one after the
        a.mp4         other in the order of their file names (the recording tool names
        b.mp4         clips `<camera>_<UTC start time>.mp4`, so this is time order)
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mkv", ".mov"})
# The id is part of the stream address, so only plain characters are allowed.
CAMERA_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


@dataclass(frozen=True)
class Camera:
    camera_id: str
    clips: tuple[Path, ...]  # played in this order


def _video_files(folder: Path) -> list[Path]:
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES),
        key=lambda p: p.name,
    )


def discover(root: Path) -> dict[str, Camera]:
    """Return the cameras in `root` by id. A missing folder gives no cameras."""
    cameras: dict[str, Camera] = {}
    if not root.is_dir():
        return cameras

    # Single files first, then folders, so that a folder replaces a single clip of the same id.
    entries = sorted(root.iterdir(), key=lambda p: (p.is_dir(), p.name))
    for entry in entries:
        if entry.is_dir():
            camera_id, clips = entry.name, _video_files(entry)
        elif entry.is_file() and entry.suffix.lower() in VIDEO_SUFFIXES:
            camera_id, clips = entry.stem, [entry]
        else:
            continue  # sidecar .json files and everything else

        if not clips:
            continue
        if not CAMERA_ID.fullmatch(camera_id):
            logger.warning("Skipping '%s': not a valid camera id", entry.name)
            continue
        if camera_id in cameras:
            logger.warning("Camera '%s' is defined twice; using '%s'", camera_id, entry.name)
        cameras[camera_id] = Camera(camera_id, tuple(clips))
    return dict(sorted(cameras.items()))
