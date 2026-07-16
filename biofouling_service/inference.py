from __future__ import annotations
import asyncio, math, time, uuid
from pathlib import Path
from typing import Any, Callable
try:
    import cv2
except Exception:
    cv2 = None
try:
    import numpy as np
except Exception:
    np = None
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None
from .config import Settings
from .schema import BBox, Detection, DetectionMessage, Polygon, ErrorMessage

ERROR_CODES = {"MODEL_MISSING","SOURCE_UNAVAILABLE","SOURCE_TIMEOUT","INFERENCE_ERROR","GPU_UNAVAILABLE","INTERNAL_ERROR"}

def parse_source(src: str): return int(src) if str(src).isdigit() else src

def simplify_polygon(points: list[tuple[float,float]], epsilon: float, max_points: int) -> list[tuple[float,float]]:
    if not points: return []
    if cv2 is not None and np is not None and epsilon > 0 and len(points) > 2:
        arr = np.array(points, dtype=np.float32).reshape((-1,1,2))
        arr = cv2.approxPolyDP(arr, epsilon, True)
        pts = [(float(p[0][0]), float(p[0][1])) for p in arr]
    elif epsilon > 0 and len(points) > 2:
        pts = [points[0]] + [p for i,p in enumerate(points[1:-1],1) if i % max(2, int(1/epsilon)) == 0] + [points[-1]]
    else:
        pts = list(points)
    if max_points > 0 and len(pts) > max_points:
        step = len(pts) / max_points; pts = [pts[math.floor(i*step)] for i in range(max_points)]
    return pts

def normalize_polygon(points: Any, width: int, height: int) -> list[tuple[float,float]]:
    out=[]
    iterable = np.asarray(points, dtype=float).reshape((-1,2)) if np is not None else points
    for x,y in iterable:
        if x > 1 or y > 1: x, y = x / max(width,1), y / max(height,1)
        out.append((min(max(float(x),0.0),1.0), min(max(float(y),0.0),1.0)))
    return out

def result_to_message(result: Any, frame_id: int, model_path: str, epsilon: float, max_points: int) -> DetectionMessage:
    h,w = getattr(result, "orig_shape", (0,0))[:2]
    boxes = getattr(result, "boxes", None); masks = getattr(result, "masks", None); names = getattr(result, "names", {}) or {}
    xyxy = boxes.xyxy.tolist() if boxes is not None and getattr(boxes,"xyxy",None) is not None else []
    clss = boxes.cls.tolist() if boxes is not None and getattr(boxes,"cls",None) is not None else []
    confs = boxes.conf.tolist() if boxes is not None and getattr(boxes,"conf",None) is not None else []
    mask_polys = []
    if masks is not None: mask_polys = getattr(masks, "xyn", None) or getattr(masks, "xy", None) or []
    detections=[]
    for i, box in enumerate(xyxy):
        poly = normalize_polygon(mask_polys[i], w, h) if i < len(mask_polys) else []
        poly = simplify_polygon(poly, epsilon, max_points)
        cid = int(clss[i]) if i < len(clss) else -1
        detections.append(
            Detection(
                id=str(uuid.uuid4()),
                class_id=cid,
                class_name=str(names.get(cid, cid)),
                confidence=float(confs[i]) if i < len(confs) else 0.0,
                bbox=BBox(
                    x1=box[0],
                    y1=box[1],
                    x2=box[2],
                    y2=box[3],
                ),
                polygon=Polygon(
                    points=[[float(x), float(y)] for x, y in poly]
                ),
            )
        )
    speed = getattr(result, "speed", {}) or {}; inf = float(speed.get("inference", 0.0))
    return DetectionMessage(frame_id=frame_id,image_width=int(w),image_height=int(h),model=str(model_path),inference_ms=inf,detection_count=len(detections),detections=detections)

class DetectionRunner:
    def __init__(self, settings: Settings, publish: Callable[[Any], Any]):
        self.settings=settings; self.publish=publish; self.model=None; self.running=False; self.frame_id=0; self.last_error=None; self.task=None
    def load_model(self):
        self.settings.validate_model()
        if YOLO is None: raise RuntimeError("INTERNAL_ERROR: ultralytics is not installed")
        try: self.model = YOLO(self.settings.weights)
        except Exception as e:
            code = "GPU_UNAVAILABLE" if "cuda" in str(e).lower() else "INTERNAL_ERROR"; raise RuntimeError(f"{code}: {e}") from e
    async def start(self):
        self.load_model(); self.running=True; self.task=asyncio.create_task(self._loop())
    async def stop(self):
        self.running=False
        if self.task: self.task.cancel();
        if self.task:
            try: await self.task
            except asyncio.CancelledError: pass
        if cv2 is not None: cv2.destroyAllWindows()
    async def _emit_error(self, code, msg, recoverable=True):
        self.last_error={"code":code,"message":msg}; await self.publish(ErrorMessage(code=code,message=msg,recoverable=recoverable))
    async def _loop(self):
        delay=self.settings.reconnect_initial
        while self.running:
            try:
                source=parse_source(self.settings.ensure_source())
                gen = self.model.predict(source=source, conf=self.settings.confidence, device=self.settings.device, stream=True, verbose=False)
                last=time.monotonic()
                for r in gen:
                    if not self.running: break
                    self.frame_id += 1; await self.publish(result_to_message(r,self.frame_id,self.settings.weights,self.settings.polygon_epsilon,self.settings.max_polygon_points))
                    delay=self.settings.reconnect_initial; last=time.monotonic()
                    if self.settings.enable_preview and cv2 is not None: cv2.imshow("Biofouling detection service", r.plot()); cv2.waitKey(1)
                    if self.settings.max_fps > 0: await asyncio.sleep(max(0, 1/self.settings.max_fps))
                    if time.monotonic() - last > self.settings.source_timeout: await self._emit_error("SOURCE_TIMEOUT","No frames received")
            except Exception as e:
                await self._emit_error("SOURCE_UNAVAILABLE" if "source" in str(e).lower() else "INFERENCE_ERROR", str(e))
                await asyncio.sleep(delay); delay=min(delay*2,self.settings.reconnect_max)
