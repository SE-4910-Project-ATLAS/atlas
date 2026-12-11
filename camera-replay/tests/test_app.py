"""Tests of the service over real HTTP: a live server and a plain HTTP client."""

import http.client
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from fastapi import FastAPI

from app.main import create_app

StartServer = Callable[[FastAPI], str]


def lowercase(headers) -> dict[str, str]:
    return {name.lower(): value for name, value in headers.items()}


def get(url: str) -> tuple[int, dict[str, str], bytes]:
    try:
        with urllib.request.urlopen(url, timeout=20) as response:
            return response.status, lowercase(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, lowercase(error.headers), error.read()


def jpegs(body: bytes) -> list[bytes]:
    """The JPEG images of a multipart body, in order."""
    images = []
    for match in re.finditer(rb"Content-Length: (\d+)\r\n[^\r]*\r\n[^\r]*\r\n\r\n", body):
        start = match.end()
        images.append(body[start : start + int(match.group(1))])
    return images


def test_health_and_camera_list(clip_folder: Path, live_server: StartServer) -> None:
    base = live_server(create_app(clip_folder))
    assert json.loads(get(base + "/health")[2]) == {
        "status": "ok",
        "service": "camera-replay",
        "cameras": 2,
    }
    cameras = json.loads(get(base + "/cameras")[2])
    assert cameras == [
        {"id": "single", "clips": ["single.mp4"]},
        {"id": "two-clips", "clips": ["a_first.mp4", "b_second.mp4"]},
    ]


def test_service_starts_without_any_clip(tmp_path: Path, live_server: StartServer) -> None:
    base = live_server(create_app(tmp_path / "no-clips-yet"))
    assert json.loads(get(base + "/health")[2])["cameras"] == 0
    assert json.loads(get(base + "/cameras")[2]) == []


def test_unknown_camera_and_wrong_suffix_are_not_found(
    clip_folder: Path, live_server: StartServer
) -> None:
    base = live_server(create_app(clip_folder))
    assert get(base + "/cameras/unknown.mjpg")[0] == 404
    assert get(base + "/cameras/single.mp4")[0] == 404
    assert get(base + "/cameras/single")[0] == 404
    assert get(base + "/cameras/..%2Fsingle.mjpg")[0] == 404


def test_stream_is_multipart_mjpeg(clip_folder: Path, live_server: StartServer) -> None:
    base = live_server(create_app(clip_folder))
    status, headers, body = get(base + "/cameras/single.mjpg?loop=false")
    assert status == 200
    assert headers["content-type"] == "multipart/x-mixed-replace; boundary=frame"
    assert headers["cache-control"] == "no-store"
    assert len(jpegs(body)) == 6


def test_two_connections_get_the_same_frames_in_the_same_order(
    clip_folder: Path, live_server: StartServer
) -> None:
    base = live_server(create_app(clip_folder))
    url = base + "/cameras/two-clips.mjpg?loop=false"
    first, second = jpegs(get(url)[2]), jpegs(get(url)[2])
    assert len(first) == 7
    assert first == second


READ_WITH_OPENCV = """
import sys
import cv2

capture = cv2.VideoCapture(sys.argv[1])
assert capture.isOpened(), "the stream could not be opened"
for _ in range(5):
    ok, image = capture.read()
    assert ok, "a frame could not be read"
    assert image.shape == (48, 64, 3), image.shape
capture.release()
"""


def test_opencv_opens_the_stream_like_a_real_camera(
    clip_folder: Path, live_server: StartServer
) -> None:
    """The vision service opens a replayed camera like any other MJPEG camera.

    OpenCV runs in its own process: while it waits for the stream, it does not let the
    server of this test process run.
    """
    base = live_server(create_app(clip_folder))
    result = subprocess.run(
        [sys.executable, "-c", READ_WITH_OPENCV, base + "/cameras/single.mjpg"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_sending_times_are_logged_and_stop_when_the_client_leaves(
    clip_folder: Path, tmp_path: Path, live_server: StartServer
) -> None:
    log_dir = tmp_path / "logs"
    base = live_server(create_app(clip_folder, log_dir))

    address = urlsplit(base)
    connection = http.client.HTTPConnection(address.hostname, address.port, timeout=20)
    connection.request("GET", "/cameras/single.mjpg")  # loops until the client leaves
    response = connection.getresponse()
    received = b""
    while received.count(b"--frame") < 4:
        received += response.read1(4096)
    connection.close()

    (log_file,) = log_dir.glob("frames-*.csv")

    def row_count() -> int:
        return len(log_file.read_text(encoding="utf-8").splitlines())

    # The stream notices that the client has gone and stops sending.
    deadline = time.monotonic() + 10
    previous = -1
    while time.monotonic() < deadline:
        time.sleep(0.3)
        count = row_count()
        if count == previous:
            break
        previous = count
    else:
        pytest.fail("the stream goes on after the client has left")

    rows = [line.split(",") for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert rows[0][0] == "stream_id"
    assert len(rows) >= 5  # the header and at least four frames
    assert {r[1] for r in rows[1:]} == {"single"}
