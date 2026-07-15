from __future__ import annotations

from typing import Any

from .schema import BBox, Detection, DetectionMessage, Polygon


def build_synthetic_detection_message(
    *,
    frame_id: int,
    image_width: int = 640,
    image_height: int = 360,
    offset: float = 0.15,
) -> DetectionMessage:
    width = max(int(image_width), 1)
    height = max(int(image_height), 1)
    box_x1 = int(round(width * (0.18 + offset)))
    box_y1 = int(round(height * (0.22 + offset * 0.5)))
    box_x2 = int(round(width * (0.42 + offset)))
    box_y2 = int(round(height * (0.58 + offset * 0.5)))

    polygon_points = [
        [0.18 + offset, 0.20 + offset * 0.5],
        [0.34 + offset, 0.18 + offset * 0.5],
        [0.46 + offset, 0.30 + offset * 0.5],
        [0.44 + offset, 0.52 + offset * 0.5],
        [0.28 + offset, 0.62 + offset * 0.5],
        [0.16 + offset, 0.48 + offset * 0.5],
    ]

    return DetectionMessage(
        frame_id=frame_id,
        image_width=width,
        image_height=height,
        model="synthetic-overlay-test",
        inference_ms=8.0,
        detection_count=1,
        detections=[
            Detection(
                id=f"synthetic-{frame_id}",
                class_id=2,
                class_name="botrylloides_violaceus",
                confidence=0.93,
                bbox=BBox(x1=float(box_x1), y1=float(box_y1), x2=float(box_x2), y2=float(box_y2)),
                polygon=Polygon(points=[[float(x), float(y)] for x, y in polygon_points]),
            )
        ],
    )
