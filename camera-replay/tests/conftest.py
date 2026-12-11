import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest
import uvicorn
from fastapi import FastAPI


def write_clip(path: Path, frames: int, fps: float = 50.0, seed: int = 0) -> Path:
    """Write a small test clip in which every frame looks different."""
    size = (64, 48)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for i in range(frames):
        image = np.full((size[1], size[0], 3), 30 + seed * 70, dtype=np.uint8)
        cv2.rectangle(image, (2 + i * 3, 10), (14 + i * 3, 30), (0, 200, 255), -1)
        writer.write(image)
    writer.release()
    return path


@pytest.fixture
def clip_folder(tmp_path: Path) -> Path:
    """camera `single` (one clip of 6 frames) and camera `two-clips` (4 + 3 frames)."""
    folder = tmp_path / "clips"
    (folder / "two-clips").mkdir(parents=True)
    write_clip(folder / "single.mp4", 6, seed=0)
    write_clip(folder / "two-clips" / "b_second.mp4", 3, seed=2)
    write_clip(folder / "two-clips" / "a_first.mp4", 4, seed=1)
    (folder / "two-clips" / "a_first.json").write_text("{}", encoding="utf-8")  # sidecar
    return folder


@pytest.fixture
def live_server() -> Iterator[Callable[[FastAPI], str]]:
    """Start an app on a free local port; returns its base address."""
    servers: list[tuple[uvicorn.Server, threading.Thread]] = []

    def start(app: FastAPI) -> str:
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            assert time.monotonic() < deadline, "the test server did not start"
            time.sleep(0.01)
        servers.append((server, thread))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"

    yield start

    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=10)
