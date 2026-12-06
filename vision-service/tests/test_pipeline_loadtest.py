from types import SimpleNamespace

import pytest

from app.ingest.models import CameraConfig, SourceType
from app.pipeline.loadtest import Sample, report, run_load_test, spread, summarise, write_csv


def sample(t, a, b, cpu=50.0, ram=1000.0, gpu=60.0, gpu_mb=3000.0):
    return Sample(t, {"cam-a": a, "cam-b": b}, cpu, ram, gpu, gpu_mb, 8188.0)


SAMPLES = [
    sample(5, 25, 20),
    sample(35, 175, 100),  # first sample after a 30 s warm-up
    sample(65, 325, 250, cpu=80.0, ram=1200.0, gpu=90.0, gpu_mb=4000.0),
]


# Tests: NFR-02 rev 1
def test_rates_are_taken_after_the_warm_up():
    summary = summarise(SAMPLES, warmup=30)
    assert summary.fps == {"cam-a": 5.0, "cam-b": 5.0}
    assert summary.meets_nfr_02


def test_a_slow_stream_fails_nfr_02():
    summary = summarise([sample(35, 0, 0), sample(65, 150, 120)], warmup=30)
    assert summary.min_fps == 4.0 and summary.mean_fps == 4.5
    assert not summary.meets_nfr_02


def test_resources():
    summary = summarise(SAMPLES, warmup=30)
    assert (summary.cpu_mean, summary.cpu_max) == (65.0, 80.0)
    assert summary.ram_max_mb == 1200.0
    assert (summary.gpu_mean, summary.gpu_max, summary.gpu_mb_max) == (75.0, 90.0, 4000.0)


def test_missing_gpu_is_reported_as_not_measured():
    samples = [
        Sample(35, {"c": 0}, None, None, None, None, None),
        Sample(65, {"c": 150}, None, None, None, None, None),
    ]
    summary = summarise(samples, warmup=30)
    assert summary.gpu_mean is None
    assert "GPU: mean not measured" in report(summary, 1, samples, [])


def test_a_run_that_ends_in_the_warm_up_is_refused():
    with pytest.raises(ValueError, match="too short"):
        summarise(SAMPLES[:1], warmup=30)


def test_the_first_camera_is_repeated_up_to_the_number_of_streams():
    cameras = [
        CameraConfig("izum-001", SourceType.MJPEG, "http://a/1.mjpg"),
        CameraConfig("ibb-002", SourceType.HLS, "http://b/2.m3u8"),
    ]
    chosen = spread(cameras, 5)
    assert [c.camera_id for c in chosen] == [
        "izum-001",
        "ibb-002",
        "izum-001-03",
        "izum-001-04",
        "izum-001-05",
    ]
    assert chosen[3].url == cameras[0].url
    assert [c.camera_id for c in spread(cameras, 1)] == ["izum-001"]


def test_the_report_names_the_verdict_and_the_slowest_streams():
    summary = summarise(SAMPLES, warmup=30)
    text = report(summary, 2, SAMPLES, ["cam-b"])
    assert "NFR-02: met" in text and "Ended early" in text and "cam-b" in text


def test_csv(tmp_path):
    path = tmp_path / "load.csv"
    write_csv(path, SAMPLES)
    header, first = path.read_text(encoding="utf-8").splitlines()[:2]
    assert header == "t_s,cpu_percent,ram_mb,gpu_percent,gpu_mb,gpu_total_mb,cam-a,cam-b"
    assert first.startswith("5,50.0,1000.0,60.0,3000.0,8188.0,25,20")


class FakeRunner:
    """Like PipelineRunner: after stop() every camera has ended."""

    def __init__(self):
        self.stopped = False
        self.stats = [SimpleNamespace(camera_id="cam-a", frames_processed=3)]

    @property
    def ended(self):
        return ["cam-a"] if self.stopped else []

    def start(self):
        pass

    def stop(self):
        self.stopped = True

    def wait(self, timeout=None):
        return True


def test_streams_that_ran_to_the_end_are_not_reported_as_ended_early():
    samples = run_load_test(FakeRunner(), duration=0.05, interval=0.01)
    assert samples and all(s.ended == () for s in samples)
