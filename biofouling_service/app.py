from __future__ import annotations
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn
from .broadcaster import Broadcaster
from .config import Settings, parse_args
from .inference import DetectionRunner
from .schema import StatusMessage

settings = Settings(); broadcaster = Broadcaster(); runner: DetectionRunner | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global runner
    await broadcaster.start(); runner = DetectionRunner(settings, broadcaster.broadcast)
    try: await runner.start()
    except FileNotFoundError: raise
    try: yield
    finally:
        if runner: await runner.stop()
        await broadcaster.stop()

app = FastAPI(title="Biofouling AI Detection Service", version="4.0", lifespan=lifespan)

@app.get("/health")
def health(): return {"ok": True, "protocol_version": "1.0"}
@app.get("/status")
def status():
    r = runner
    return StatusMessage(running=bool(r and r.running), source=settings.source, model=settings.weights, frame_id=(r.frame_id if r else 0), subscribers=len(broadcaster.clients), last_error=(r.last_error if r else None)).model_dump()
@app.websocket("/api/v1/detections/ws")
async def websocket_endpoint(ws: WebSocket):
    await broadcaster.connect(ws)
    try:
        while True: await ws.receive_text()
    except WebSocketDisconnect: broadcaster.disconnect(ws)
    except Exception: broadcaster.disconnect(ws)

def main(argv=None):
    global settings
    settings = parse_args(argv); settings.validate_model()
    uvicorn.run(app, host=settings.host, port=settings.port, reload=False)
if __name__ == "__main__": main()
