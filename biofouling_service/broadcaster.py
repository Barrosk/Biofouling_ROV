from __future__ import annotations
import asyncio
from typing import Any
from fastapi import WebSocket
from .schema import HelloMessage, HeartbeatMessage
class Broadcaster:
    def __init__(self): self.clients:set[WebSocket]=set(); self.last_message=None; self.frame_id=None; self.heartbeat_task=None; self.running=False
    async def connect(self, ws: WebSocket):
        await ws.accept(); self.clients.add(ws); await ws.send_json(HelloMessage().model_dump())
    def disconnect(self, ws: WebSocket): self.clients.discard(ws)
    async def broadcast(self, msg: Any):
        data = msg.model_dump() if hasattr(msg,"model_dump") else msg; self.last_message=data
        if data.get("type")=="detections": self.frame_id=data.get("frame_id")
        dead=[]
        for ws in list(self.clients):
            try: await ws.send_json(data)
            except Exception: dead.append(ws)
        for ws in dead: self.disconnect(ws)
    async def start(self):
        self.running=True; self.heartbeat_task=asyncio.create_task(self._heartbeat())
    async def stop(self):
        self.running=False
        if self.heartbeat_task: self.heartbeat_task.cancel()
    async def _heartbeat(self):
        while self.running:
            await self.broadcast(HeartbeatMessage(frame_id=self.frame_id, subscribers=len(self.clients)))
            await asyncio.sleep(1)
