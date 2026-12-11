"""Load test: many streams at once, FPS per stream and GPU / CPU / RAM use (S4PT-61, NFR-02).

    python -m app.pipeline.loadtest --config cameras.local.toml --streams 16 --duration 300 \
        --csv load.csv --device cuda:0

The cameras of the file are used first; if there are fewer than --streams, the first one
is repeated (ids <id>-02, <id>-03, ...), each with its own reader and tracker. Use cameras
that do not end: replayed clips from the camera-replay service (type "mjpeg", it loops),
not `file` cameras, which stop at the end of the clip. Events go to memory, not to Redis.

The processing rate of a stream is the number of frames the pipeline processed per second
of wall-clock time after a warm-up. NFR-02 asks for at least 5 per stream; the pipeline
never asks for more than 5 except while a candidate is in view (12.5), so a lower value
means the machine cannot keep up. The GPU is read with nvidia-smi, CPU and RAM of this
process with psutil (installed with Ultralytics).
"""

import argparse
import csv
import logging
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

from app.ingest.config import load_cameras
from app.ingest.models import CameraConfig
from app.pipeline.beacon import beacon_of
from app.pipeline.camera import CameraPipeline
from app.pipeline.events import run_id_now
from app.pipeline.runner import PipelineRunner
from app.pipeline.settings import PipelineSettings
from app.pipeline.sink import MemorySink

NFR_02_FPS = 5.0


@dataclass(frozen=True)
class Sample:
    t: float  # seconds since the start
    processed: dict[str, int]  # frames processed so far, per camera
    cpu_percent: float | None  # of this process; 100 = one core
    ram_mb: float | None  # resident memory of this process
    gpu_percent: float | None
    gpu_mb: float | None
    gpu_total_mb: float | None
    ended: tuple[str, ...] = ()  # cameras whose thread had already finished at this time


@dataclass(frozen=True)
class Summary:
    fps: dict[str, float]  # per stream, after the warm-up
    min_fps: float
    mean_fps: float
    meets_nfr_02: bool
    cpu_mean: float | None
    cpu_max: float | None
    ram_max_mb: float | None
    gpu_mean: float | None
    gpu_max: float | None
    gpu_mb_max: float | None


def _stat(values: list[float | None], how) -> float | None:
    kept = [v for v in values if v is not None]
    return how(kept) if kept else None


def summarise(samples: list[Sample], warmup: float, target: float = NFR_02_FPS) -> Summary:
    """Rates between the first sample after the warm-up and the last sample."""
    after = [s for s in samples if s.t >= warmup]
    if len(after) < 2:
        raise ValueError("The run was too short: no samples after the warm-up")
    first, last = after[0], after[-1]
    span = last.t - first.t
    fps = {c: (last.processed[c] - first.processed[c]) / span for c in last.processed}
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    return Summary(
        fps=fps,
        min_fps=min(fps.values()),
        mean_fps=mean(list(fps.values())),
        meets_nfr_02=min(fps.values()) >= target,
        cpu_mean=_stat([s.cpu_percent for s in after], mean),
        cpu_max=_stat([s.cpu_percent for s in after], max),
        ram_max_mb=_stat([s.ram_mb for s in after], max),
        gpu_mean=_stat([s.gpu_percent for s in after], mean),
        gpu_max=_stat([s.gpu_percent for s in after], max),
        gpu_mb_max=_stat([s.gpu_mb for s in after], max),
    )


def gpu_usage() -> tuple[float, float, float] | None:
    """(utilisation %, used MB, total MB) of the first GPU, or None without nvidia-smi."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.splitlines()[0]
        util, used, total = (float(v) for v in out.split(","))
    except subprocess.SubprocessError, ValueError, IndexError:
        return None
    return util, used, total


def spread(cameras: list[CameraConfig], streams: int) -> list[CameraConfig]:
    """`streams` cameras: those of the file, then copies of the first one."""
    chosen = cameras[:streams]
    first = cameras[0]
    for n in range(len(chosen) + 1, streams + 1):
        chosen.append(replace(first, camera_id=f"{first.camera_id}-{n:02d}"))
    return chosen


# Implements: NFR-02 rev 1
def run_load_test(
    runner: PipelineRunner, duration: float, interval: float = 5.0, warmup: float = 30.0
) -> list[Sample]:
    try:
        import psutil

        process = psutil.Process()
        process.cpu_percent(None)  # the first call only starts the measurement
    except ImportError:
        psutil, process = None, None

    started = time.monotonic()
    runner.start()
    samples: list[Sample] = []
    try:
        while time.monotonic() - started < duration:
            time.sleep(interval)
            gpu = gpu_usage()
            samples.append(
                Sample(
                    t=time.monotonic() - started,
                    processed={s.camera_id: s.frames_processed for s in runner.stats},
                    cpu_percent=process.cpu_percent(None) if process else None,
                    ram_mb=process.memory_info().rss / 2**20 if process else None,
                    gpu_percent=gpu[0] if gpu else None,
                    gpu_mb=gpu[1] if gpu else None,
                    gpu_total_mb=gpu[2] if gpu else None,
                    ended=tuple(runner.ended),
                )
            )
            print(
                f"{samples[-1].t:6.0f} s  {sum(samples[-1].processed.values())} frames", flush=True
            )
    except KeyboardInterrupt:
        pass
    runner.stop()
    runner.wait(30)
    return samples


def write_csv(path: Path, samples: list[Sample]) -> None:
    cameras = sorted(samples[0].processed) if samples else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["t_s", "cpu_percent", "ram_mb", "gpu_percent", "gpu_mb", "gpu_total_mb", *cameras]
        )
        for s in samples:
            writer.writerow(
                [
                    round(s.t, 1),
                    s.cpu_percent,
                    s.ram_mb,
                    s.gpu_percent,
                    s.gpu_mb,
                    s.gpu_total_mb,
                    *(s.processed[c] for c in cameras),
                ]
            )


def report(summary: Summary, streams: int, samples: list[Sample], ended_early: list[str]) -> str:
    def fmt(value: float | None, unit: str = "") -> str:
        return "not measured" if value is None else f"{value:.1f}{unit}"

    lines = [
        f"Streams: {streams}",
        f"Processed frames per second and stream: min {summary.min_fps:.2f}, "
        f"mean {summary.mean_fps:.2f} (NFR-02: at least {NFR_02_FPS:.0f})",
        "NFR-02: " + ("met" if summary.meets_nfr_02 else "NOT met"),
        f"CPU of the service: mean {fmt(summary.cpu_mean, ' %')}, max {fmt(summary.cpu_max, ' %')} "
        "(100 % = one core)",
        f"RAM of the service: max {fmt(summary.ram_max_mb, ' MB')}",
        f"GPU: mean {fmt(summary.gpu_mean, ' %')}, max {fmt(summary.gpu_max, ' %')}, "
        f"memory max {fmt(summary.gpu_mb_max, ' MB')}"
        + (f" of {samples[-1].gpu_total_mb:.0f} MB" if samples[-1].gpu_total_mb else ""),
    ]
    if ended_early:
        lines.append(
            f"Ended early (a stream that stops gives too low a rate): {', '.join(ended_early)}"
        )
    slow = sorted(summary.fps.items(), key=lambda item: item[1])[:3]
    lines.append("Slowest streams: " + ", ".join(f"{c} {v:.2f}" for c, v in slow))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, help="camera file (default: ATLAS_CAMERAS_FILE)")
    parser.add_argument("--streams", type=int, default=16)
    parser.add_argument("--duration", type=float, default=300.0, help="seconds")
    parser.add_argument("--warmup", type=float, default=30.0, help="seconds left out of the rates")
    parser.add_argument(
        "--models-dir", type=Path, default=Path(os.environ.get("ATLAS_MODELS_DIR", "models"))
    )
    parser.add_argument("--device", default=os.environ.get("ATLAS_DEVICE") or None)
    parser.add_argument("--csv", type=Path, help="write the samples to this file")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)
    cameras = spread(load_cameras(args.config), args.streams)

    from app.pipeline.ultralytics_models import UltralyticsModels

    settings = PipelineSettings()
    models = UltralyticsModels(args.models_dir, settings, args.device)
    run_id = run_id_now()
    beacon = beacon_of(models)

    def make_pipeline(camera_id: str) -> CameraPipeline:
        return CameraPipeline(
            camera_id,
            models.tracker(),
            models.classifier(),
            settings,
            run_id=run_id,
            beacon=beacon,
        )

    runner = PipelineRunner(cameras, make_pipeline, MemorySink())
    samples = run_load_test(runner, args.duration, warmup=args.warmup)
    # Read from the last sample: after the run every thread has been stopped and has ended.
    ended_early = list(samples[-1].ended) if samples else []
    if args.csv:
        write_csv(args.csv, samples)
    print()
    print(report(summarise(samples, args.warmup), len(cameras), samples, ended_early))
    return 0


if __name__ == "__main__":
    sys.exit(main())
