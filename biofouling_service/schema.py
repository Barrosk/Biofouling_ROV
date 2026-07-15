from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field


PROTOCOL_VERSION = "1.0"


class BBox(BaseModel):
    format: Literal["xyxy_pixels"] = "xyxy_pixels"
    x1: float
    y1: float
    x2: float
    y2: float


class Polygon(BaseModel):
    format: Literal["normalized_xy"] = "normalized_xy"
    points: list[list[float]] = Field(default_factory=list)


class Detection(BaseModel):
    id: str
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BBox
    polygon: Polygon = Field(default_factory=Polygon)


class BaseMessage(BaseModel):
    type: str
    protocol_version: str = PROTOCOL_VERSION
    timestamp: float = Field(default_factory=time.time)


class HelloMessage(BaseMessage):
    type: Literal["hello"] = "hello"
    service: str = "biofouling-detection"
    supported_types: list[str] = Field(
        default_factory=lambda: [
            "hello",
            "heartbeat",
            "status",
            "detections",
            "error",
        ]
    )


class HeartbeatMessage(BaseMessage):
    type: Literal["heartbeat"] = "heartbeat"
    frame_id: int | None = None
    subscribers: int = 0
    fps: float = 0.0
    last_frame_age_ms: float | None = None
    last_inference_ms: float | None = None
    source_connected: bool = True


class StatusMessage(BaseMessage):
    type: Literal["status"] = "status"
    running: bool
    source: str
    model: str
    frame_id: int = 0
    subscribers: int = 0
    last_error: dict[str, Any] | None = None


class DetectionMessage(BaseMessage):
    type: Literal["detections"] = "detections"
    frame_id: int
    image_width: int
    image_height: int
    model: str
    inference_ms: float
    detection_count: int
    detections: list[Detection]


class ErrorMessage(BaseMessage):
    type: Literal["error"] = "error"
    code: str
    message: str
    recoverable: bool = True
