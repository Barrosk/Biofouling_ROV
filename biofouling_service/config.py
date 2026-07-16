from __future__ import annotations
import argparse, json, os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

BLUEOS_STREAMS_URL = os.getenv("BLUEOS_STREAMS_URL", "http://host.docker.internal:6020/streams")


def _extract_blueos_stream_endpoint(payload: object) -> str | None:
    if not isinstance(payload, list):
        return None
    for stream in payload:
        if not isinstance(stream, dict):
            continue
        if stream.get("running") is not True:
            continue
        video_and_stream = stream.get("video_and_stream")
        if not isinstance(video_and_stream, dict):
            continue
        stream_information = video_and_stream.get("stream_information")
        if not isinstance(stream_information, dict):
            continue
        endpoint = stream_information.get("endpoint")
        if isinstance(endpoint, str) and endpoint:
            return endpoint
    return None


def resolve_source(explicit_source: str | None = None, streams_url: str | None = None) -> str:
    if explicit_source is not None:
        return explicit_source
    env_source = os.getenv("AI_SOURCE") or os.getenv("BLUE_ROV_CAMERA_URL")
    if env_source:
        return env_source
    try:
        with urlopen(streams_url or BLUEOS_STREAMS_URL, timeout=1.0) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return "0"
    endpoint = _extract_blueos_stream_endpoint(payload)
    return endpoint or "0"


@dataclass(slots=True)
class Settings:
    source: str = field(default_factory=lambda: resolve_source())
    weights: str = os.getenv("AI_WEIGHTS", "runs/segment/train-4/weights/best.pt")
    confidence: float = float(os.getenv("AI_CONFIDENCE", "0.25"))
    device: str | None = os.getenv("AI_DEVICE") or None
    host: str = os.getenv("AI_HOST", "0.0.0.0")
    port: int = int(os.getenv("AI_PORT", "8765"))
    max_fps: float = float(os.getenv("AI_MAX_FPS", "10"))
    enable_preview: bool = os.getenv("AI_ENABLE_PREVIEW", "false").lower() in {"1","true","yes","on"}
    polygon_epsilon: float = float(os.getenv("AI_POLYGON_EPSILON", "0.002"))
    max_polygon_points: int = int(os.getenv("AI_MAX_POLYGON_POINTS", "80"))
    source_timeout: float = 10.0
    reconnect_initial: float = 1.0
    reconnect_max: float = 30.0
    def validate_model(self) -> None:
        if not Path(self.weights).is_file():
            raise FileNotFoundError(f"MODEL_MISSING: {self.weights}")

def parse_args(argv=None) -> Settings:
    s = Settings(); p = argparse.ArgumentParser()
    p.add_argument("--source", default=s.source); p.add_argument("--weights", default=s.weights)
    p.add_argument("--confidence", "--conf", type=float, default=s.confidence); p.add_argument("--device", default=s.device)
    p.add_argument("--host", default=s.host); p.add_argument("--port", type=int, default=s.port)
    p.add_argument("--max-fps", type=float, default=s.max_fps); p.add_argument("--enable-preview", action="store_true", default=s.enable_preview)
    p.add_argument("--polygon-epsilon", type=float, default=s.polygon_epsilon); p.add_argument("--max-polygon-points", type=int, default=s.max_polygon_points)
    a = p.parse_args(argv)
    return Settings(a.source,a.weights,a.confidence,a.device,a.host,a.port,a.max_fps,a.enable_preview,a.polygon_epsilon,a.max_polygon_points)
