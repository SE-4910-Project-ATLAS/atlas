"""Log the sending time of every frame, so that the NFR-09 chain can be measured on replays.

One CSV file is started every time the service starts (`frames-<UTC start time>.csv`),
with one row per frame sent:

    stream_id    one connection of one client (s1, s2, ...)
    camera_id    the replayed camera
    frame_index  number of the frame within the stream, counted from 0; the stream reader
                 sees the same frames in the same order, so its n-th frame is this row
    clip         file name of the clip the frame comes from (never a path)
    clip_frame   number of the frame within that clip, counted from 0
    sent_at      UTC time at which the frame was handed to the network layer
"""

import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

HEADER = "stream_id,camera_id,frame_index,clip,clip_frame,sent_at"


def utc_text(moment: datetime) -> str:
    """ISO 8601 UTC with milliseconds and `Z`, like every `ts` in contracts/."""
    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class FrameLog:
    """Appends one row per frame; safe to use from the threads of several streams."""

    def __init__(self, file: TextIO | None = None) -> None:
        self._file = file
        self._lock = threading.Lock()

    @classmethod
    def in_directory(cls, directory: Path | None, started: datetime | None = None) -> FrameLog:
        """Start a new log file in `directory`; without a directory nothing is logged."""
        if directory is None:
            return cls()
        directory.mkdir(parents=True, exist_ok=True)
        started = started or datetime.now(UTC)
        path = directory / f"frames-{started.astimezone(UTC):%Y%m%dT%H%M%SZ}.csv"
        file = path.open("a", encoding="utf-8", newline="", buffering=1)  # one flush per row
        if path.stat().st_size == 0:
            file.write(HEADER + "\n")
        return cls(file)

    def write(
        self,
        stream_id: str,
        camera_id: str,
        frame_index: int,
        clip: str,
        clip_frame: int,
        sent_at: str,
    ) -> None:
        if self._file is None:
            return
        row = f"{stream_id},{camera_id},{frame_index},{clip},{clip_frame},{sent_at}\n"
        with self._lock:
            if not self._file.closed:
                self._file.write(row)

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.close()
