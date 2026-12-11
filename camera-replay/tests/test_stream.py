import io
import itertools
import re
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from app.clips import discover
from app.framelog import HEADER, FrameLog
from app.stream import mjpeg_parts

FIXED_TIME = datetime(2026, 12, 5, 9, 0, 0, tzinfo=UTC)


class FakeTime:
    """A clock that only moves when the stream waits."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def parse(part: bytes) -> tuple[dict[str, str], bytes]:
    head, _, rest = part.partition(b"\r\n\r\n")
    lines = head.decode("ascii").split("\r\n")
    assert lines[0] == "--frame"
    headers = dict(line.split(": ", 1) for line in lines[1:])
    assert rest.endswith(b"\r\n")
    return headers, rest[:-2]


def play(camera, loop=False, count=None, log=None, fake=None):
    fake = fake or FakeTime()
    parts = mjpeg_parts(
        camera,
        stream_id="s1",
        loop=loop,
        frame_log=log,
        clock=fake.clock,
        sleep=fake.sleep,
        now=lambda: FIXED_TIME,
    )
    return list(itertools.islice(parts, count))


def log_rows(file: io.StringIO) -> list[list[str]]:
    return [line.split(",") for line in file.getvalue().splitlines()]


def test_every_frame_is_one_part_with_its_headers(clip_folder: Path) -> None:
    parts = play(discover(clip_folder)["single"])
    assert len(parts) == 6
    for index, part in enumerate(parts):
        headers, jpeg = parse(part)
        assert headers["Content-Type"] == "image/jpeg"
        assert int(headers["Content-Length"]) == len(jpeg)
        assert headers["X-Frame-Index"] == str(index)
        assert headers["X-Sent-At"] == "2026-12-05T09:00:00.000Z"
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (48, 64, 3)


def test_playing_the_same_clip_twice_gives_the_same_frames(clip_folder: Path) -> None:
    camera = discover(clip_folder)["two-clips"]
    first, second = play(camera), play(camera)
    assert len(first) == 7
    assert first == second  # the same bytes in the same order
    assert len({parse(p)[1] for p in first}) == 7  # and the frames differ from each other


def test_clips_of_a_camera_are_played_one_after_the_other(clip_folder: Path) -> None:
    log = io.StringIO()
    play(discover(clip_folder)["two-clips"], log=FrameLog(log))
    rows = log_rows(log)
    assert [r[3] for r in rows] == ["a_first.mp4"] * 4 + ["b_second.mp4"] * 3
    assert [r[4] for r in rows] == ["0", "1", "2", "3", "0", "1", "2"]
    assert [r[2] for r in rows] == [str(i) for i in range(7)]


def test_with_loop_the_first_clip_follows_the_last(clip_folder: Path) -> None:
    log = io.StringIO()
    parts = play(discover(clip_folder)["two-clips"], loop=True, count=9, log=FrameLog(log))
    assert len(parts) == 9
    rows = log_rows(log)
    assert [r[3] for r in rows[6:]] == ["b_second.mp4", "a_first.mp4", "a_first.mp4"]
    assert [r[2] for r in rows] == [str(i) for i in range(9)]  # frame_index goes on
    assert parse(parts[7])[1] == parse(parts[0])[1]  # the stream starts over with frame 0


def test_frames_are_sent_in_real_time(clip_folder: Path) -> None:
    fake = FakeTime()
    play(discover(clip_folder)["single"], fake=fake)  # 6 frames at 50 fps
    assert len(fake.sleeps) == 5
    assert all(abs(s - 0.02) < 1e-6 for s in fake.sleeps)


def test_a_late_stream_does_not_send_a_burst(clip_folder: Path) -> None:
    fake = FakeTime()
    camera = discover(clip_folder)["single"]
    parts = mjpeg_parts(
        camera,
        stream_id="s1",
        loop=False,
        clock=fake.clock,
        sleep=fake.sleep,
        now=lambda: FIXED_TIME,
    )
    next(parts)
    fake.now += 5.0  # the service was blocked for 5 s
    next(parts)
    next(parts)
    assert fake.sleeps and all(abs(s - 0.02) < 1e-6 for s in fake.sleeps)


def test_a_clip_that_cannot_be_read_ends_the_stream(tmp_path: Path) -> None:
    (tmp_path / "broken.mp4").write_bytes(b"this is not a video")
    camera = discover(tmp_path)["broken"]
    assert play(camera, loop=True, count=5) == []


def test_log_rows_hold_no_path_and_start_with_a_header(clip_folder: Path) -> None:
    file = io.StringIO()
    file.write(HEADER + "\n")
    play(discover(clip_folder)["single"], count=2, log=FrameLog(file))
    rows = log_rows(file)
    assert rows[0] == HEADER.split(",")
    assert rows[1] == ["s1", "single", "0", "single.mp4", "0", "2026-12-05T09:00:00.000Z"]
    assert not re.search(r"[\\/]", file.getvalue())
