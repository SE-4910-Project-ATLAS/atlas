"""Stages S1-S4 of the vision pipeline for emergency vehicles (S4PT-61)."""

from app.pipeline.camera import CameraPipeline
from app.pipeline.decision import TrackDecider
from app.pipeline.events import emergency_vehicle_event
from app.pipeline.models import CropClassifier, TrackedVehicle, VehicleTracker
from app.pipeline.rate import RateController
from app.pipeline.runner import PipelineRunner
from app.pipeline.settings import PipelineSettings
from app.pipeline.sink import EventSink, RedisStreamSink

__all__ = [
    "CameraPipeline",
    "CropClassifier",
    "EventSink",
    "PipelineRunner",
    "PipelineSettings",
    "RateController",
    "RedisStreamSink",
    "TrackDecider",
    "TrackedVehicle",
    "VehicleTracker",
    "emergency_vehicle_event",
]
