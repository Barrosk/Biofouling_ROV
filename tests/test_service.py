import asyncio, json, os, types
from pathlib import Path
from urllib.error import URLError

import pytest
from biofouling_service import config as config_module
from biofouling_service.schema import DetectionMessage, HelloMessage, HeartbeatMessage
from biofouling_service.inference import normalize_polygon, simplify_polygon, result_to_message
from biofouling_service.config import Settings
from biofouling_service.simulate import build_synthetic_detection_message

class T(list):
    def tolist(self): return list(self)
class Boxes:
    xyxy=T([[1,2,3,4]]); cls=T([2]); conf=T([0.9])
class Masks:
    xyn=[[(0,0),(0.5,0),(0.5,0.5),(0,0.5)]]
class Result:
    orig_shape=(100,200); boxes=Boxes(); masks=Masks(); names={2:"botrylloides_violaceus"}; speed={"inference":12.3}

def test_schema_serialization():
    assert DetectionMessage(frame_id=1,image_width=1,image_height=1,model="m",inference_ms=0,detection_count=0,detections=[]).model_dump()["type"] == "detections"
def test_hello_message(): assert "detections" in HelloMessage().supported_types
def test_heartbeat_message(): assert HeartbeatMessage(subscribers=2).type == "heartbeat"
def test_empty_detection_frames():
    r=types.SimpleNamespace(orig_shape=(10,20), boxes=None, masks=None, names={}, speed={})
    m=result_to_message(r,1,"m",0.1,10); assert m.detection_count == 0 and m.detections == []
def test_bounding_box_conversion(): assert result_to_message(Result(),1,"m",0,10).detections[0].bbox.x2 == 3
def test_polygon_normalization(): assert normalize_polygon([(100,50)],200,100) == [(0.5,0.5)]
def test_polygon_simplification(): assert len(simplify_polygon([(0,0),(0.1,0),(1,0),(1,1)],0.5,10)) < 4
def test_polygon_point_limits(): assert len(simplify_polygon([(i/100,0) for i in range(100)],0,5)) == 5
def test_synthetic_detection_payload_matches_protocol():
    msg = build_synthetic_detection_message(frame_id=7, image_width=640, image_height=360, offset=0.15)
    assert msg.protocol_version == "1.0"
    assert msg.detection_count == 1
    det = msg.detections[0]
    assert det.class_name == "botrylloides_violaceus"
    assert 0.0 <= det.confidence <= 1.0
    assert det.bbox.format == "xyxy_pixels"
    assert det.polygon.format == "normalized_xy"
    assert det.polygon.points

def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError): Settings(weights=str(tmp_path/"missing.pt")).validate_model()

def test_blue_rov_source_from_environment(monkeypatch):
    monkeypatch.delenv("AI_SOURCE", raising=False)
    monkeypatch.setenv("BLUE_ROV_CAMERA_URL", "rtsp://192.168.2.2:8554/video")
    settings = Settings()
    assert settings.ensure_source() == "rtsp://192.168.2.2:8554/video"


def test_blueos_camera_manager_feed_is_used_when_explicit_source_missing(monkeypatch):
    class DummyResponse:
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc, tb):
            return False
        def read(self):
            return json.dumps([
                {
                    "running": True,
                    "video_and_stream": {
                        "stream_information": {
                            "endpoint": "rtsp://blueos-camera-feed"
                        }
                    }
                }
            ]).encode("utf-8")

    monkeypatch.delenv("AI_SOURCE", raising=False)
    monkeypatch.delenv("BLUE_ROV_CAMERA_URL", raising=False)
    monkeypatch.setattr(config_module, "BLUEOS_STREAMS_URL", "http://example/streams")
    monkeypatch.setattr(config_module, "urlopen", lambda *args, **kwargs: DummyResponse())
    settings = Settings()
    assert settings.ensure_source() == "rtsp://blueos-camera-feed"


def test_missing_blueos_feed_raises_without_webcam_fallback(monkeypatch):
    monkeypatch.delenv("AI_SOURCE", raising=False)
    monkeypatch.delenv("BLUE_ROV_CAMERA_URL", raising=False)
    monkeypatch.setattr(config_module, "BLUEOS_STREAMS_URL", "http://example/streams")
    monkeypatch.setattr(config_module, "urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(URLError("offline")))
    with pytest.raises(RuntimeError, match="No BlueOS camera feed available"):
        Settings().ensure_source()


def test_unavailable_source_marker():
    from biofouling_service.inference import ERROR_CODES
    assert "SOURCE_UNAVAILABLE" in ERROR_CODES


class DummyWebSocket:
    def __init__(self): self.sent=[]; self.accepted=False
    async def accept(self): self.accepted=True
    async def send_json(self, data): self.sent.append(data)

def test_websocket_connection():
    async def run():
        from biofouling_service.broadcaster import Broadcaster
        b=Broadcaster(); ws=DummyWebSocket(); await b.connect(ws)
        assert ws.accepted and ws.sent[0]["type"] == "hello"
    asyncio.run(run())

def test_multiple_subscribers():
    async def run():
        from biofouling_service.broadcaster import Broadcaster
        b=Broadcaster(); a=DummyWebSocket(); c=DummyWebSocket(); await b.connect(a); await b.connect(c)
        await b.broadcast(HeartbeatMessage(subscribers=2))
        assert len(b.clients) == 2 and a.sent[-1]["type"] == c.sent[-1]["type"] == "heartbeat"
    asyncio.run(run())


def test_broadcaster_reports_fps_from_recent_detections():
    from biofouling_service.broadcaster import Broadcaster
    b = Broadcaster()
    b.detection_timestamps.extend([100.0, 100.5, 101.0])
    assert b._estimate_fps() == 2.0


def test_graceful_shutdown(tmp_path):
    async def run():
        from biofouling_service.inference import DetectionRunner
        async def pub(_): pass
        r=DetectionRunner(Settings(weights=str(tmp_path/"m.pt")), pub)
        r.task=asyncio.create_task(asyncio.sleep(3600)); r.running=True
        await r.stop()
        assert r.running is False and r.task.cancelled()
    asyncio.run(run())
