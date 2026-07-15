from __future__ import annotations
import argparse, os
from dataclasses import dataclass
from pathlib import Path

@dataclass(slots=True)
class Settings:
    source: str = os.getenv("AI_SOURCE", "0")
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
