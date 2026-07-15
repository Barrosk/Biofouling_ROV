from __future__ import annotations
from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field

PROTOCOL_VERSION = "1.0"

class BBox(BaseModel):
    x1: float; y1: float; x2: float; y2: float
class Point(BaseModel):
    x: float = Field(ge=0.0, le=1.0); y: float = Field(ge=0.0, le=1.0)
class Detection(BaseModel):
    id: str; class_id: int; class_name: str; confidence: float; bbox: BBox; polygon: list[Point]
class BaseMessage(BaseModel):
    type: str; protocol_version: str = PROTOCOL_VERSION; timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
class HelloMessage(BaseMessage):
    type: Literal["hello"] = "hello"; service: str = "biofouling-detection"; supported_types: list[str] = ["hello","heartbeat","status","detections","error"]
class HeartbeatMessage(BaseMessage):
    type: Literal["heartbeat"] = "heartbeat"; frame_id: int | None = None; subscribers: int = 0
class StatusMessage(BaseMessage):
    type: Literal["status"] = "status"; running: bool; source: str; model: str; frame_id: int = 0; subscribers: int = 0; last_error: dict[str, Any] | None = None
class DetectionMessage(BaseMessage):
    type: Literal["detections"] = "detections"; frame_id: int; image_width: int; image_height: int; model: str; inference_ms: float; detection_count: int; detections: list[Detection]
class ErrorMessage(BaseMessage):
    type: Literal["error"] = "error"; code: str; message: str; recoverable: bool = True
