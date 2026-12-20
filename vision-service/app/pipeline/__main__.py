"""Run the emergency-vehicle pipeline on the cameras of a camera file.

    python -m app.pipeline --config cameras.local.toml --camera recorded-example \
        --events-file events.jsonl

A `file` camera is replayed at real-time speed and the run ends with the file; a stream
runs until Ctrl+C or --max-seconds. Events go to the Redis stream atlas:events
(--redis-url, or REDIS_URL) and/or to a JSON Lines file (--events-file). With Redis, the
camera status changes go to atlas:camera-status (I3) and the traffic density, one message
per camera and minute, to atlas:density (I3b); --density-file writes the density to a JSON
Lines file as well, for example to compare the counts with a manual count (NFR-06).
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from app.ingest.config import load_cameras
from app.pipeline.beacon import beacon_of
from app.pipeline.camera import CameraPipeline
from app.pipeline.events import run_id_now
from app.pipeline.runner import PipelineRunner
from app.pipeline.settings import PipelineSettings
from app.pipeline.sink import (
    DENSITY_STREAM,
    EventSink,
    FanOutSink,
    JsonLinesSink,
    RedisStreamSink,
    RetryingSink,
)
from app.pipeline.status import StatusPublisher


def build_sink(redis_url: str | None, events_file: Path | None) -> EventSink:
    sinks: list[EventSink] = []
    if redis_url:
        sinks.append(RetryingSink(RedisStreamSink.from_url(redis_url)))
    if events_file:
        sinks.append(JsonLinesSink(events_file))
    if not sinks:
        raise SystemExit(
            "No target for the events: give --redis-url (or REDIS_URL) or --events-file"
        )
    return sinks[0] if len(sinks) == 1 else FanOutSink(*sinks)


def build_density_sink(redis_url: str | None, density_file: Path | None) -> EventSink | None:
    sinks: list[EventSink] = []
    if redis_url:
        sinks.append(RetryingSink(RedisStreamSink.from_url(redis_url, DENSITY_STREAM)))
    if density_file:
        sinks.append(JsonLinesSink(density_file))
    if not sinks:
        return None
    return sinks[0] if len(sinks) == 1 else FanOutSink(*sinks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, help="camera file (default: ATLAS_CAMERAS_FILE)")
    parser.add_argument(
        "--camera", action="append", help="camera id; repeat for several (default: all)"
    )
    parser.add_argument(
        "--models-dir", type=Path, default=Path(os.environ.get("ATLAS_MODELS_DIR", "models"))
    )
    parser.add_argument(
        "--device", default=os.environ.get("ATLAS_DEVICE") or None, help="for example cuda:0 or cpu"
    )
    parser.add_argument("--redis-url", default=os.environ.get("REDIS_URL"))
    parser.add_argument("--events-file", type=Path)
    parser.add_argument("--density-file", type=Path, help="JSON Lines file for the density (I3b)")
    parser.add_argument("--max-seconds", type=float, help="stop after this many seconds")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cameras = load_cameras(args.config)
    if args.camera:
        unknown = set(args.camera) - {c.camera_id for c in cameras}
        if unknown:
            raise SystemExit(f"Unknown camera id: {', '.join(sorted(unknown))}")
        cameras = [c for c in cameras if c.camera_id in args.camera]

    from app.pipeline.ultralytics_models import UltralyticsModels

    settings = PipelineSettings()
    models = UltralyticsModels(args.models_dir, settings, args.device)
    run_id = run_id_now()
    beacon = beacon_of(models)

    count_lines = {c.camera_id: c.count_line for c in cameras}

    def make_pipeline(camera_id: str) -> CameraPipeline:
        return CameraPipeline(
            camera_id,
            models.tracker(),
            models.classifier(),
            settings,
            run_id=run_id,
            beacon=beacon,
            count_line=count_lines.get(camera_id),
        )

    # The camera status (I3) goes to Redis only; a run with --events-file alone has none.
    status = StatusPublisher.from_url(args.redis_url) if args.redis_url else None
    runner = PipelineRunner(
        cameras,
        make_pipeline,
        build_sink(args.redis_url, args.events_file),
        status=status,
        density_sink=build_density_sink(args.redis_url, args.density_file),
    )
    runner.start()
    try:
        runner.wait(args.max_seconds)
    except KeyboardInterrupt:
        pass
    runner.stop()
    runner.wait(30)
    for s in runner.stats:
        print(
            f"{s.camera_id}: {s.frames_seen} frames read, {s.frames_processed} processed "
            f"({s.processed_fps:.1f}/s), {s.events} events, {s.density} density messages, "
            f"{s.errors} errors"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
