#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
import websockets

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biofouling_service.simulate import build_synthetic_detection_message


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish synthetic detection messages for offline overlay validation")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--path", default="/api/v1/detections/ws")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--interval", type=float, default=0.5)
    return parser.parse_args()


async def publish(args: argparse.Namespace) -> None:
    uri = f"ws://{args.host}:{args.port}{args.path}"
    async with websockets.connect(uri) as websocket:
        for frame_id in range(1, args.frames + 1):
            offset = 0.0 if frame_id <= 4 else 0.08 if frame_id <= 8 else 0.16
            msg = build_synthetic_detection_message(frame_id=frame_id, offset=offset)
            await websocket.send(json.dumps(msg.model_dump()))
            print(f"published frame {frame_id}: {msg.detections[0].class_name} ({msg.detections[0].confidence:.2f})")
            if frame_id < args.frames:
                await asyncio.sleep(args.interval)
        await asyncio.sleep(0.2)


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(publish(args))
