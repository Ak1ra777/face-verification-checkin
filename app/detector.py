"""Face detection helpers built on MediaPipe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FaceBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float


class MediaPipeFaceDetector:
    def __init__(self, min_confidence: float):
        import mediapipe as mp

        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=min_confidence,
        )

    def detect_primary(self, frame_bgr: Any) -> FaceBox | None:
        import cv2

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._detector.process(rgb)
        if not result.detections:
            return None

        detection = max(result.detections, key=lambda item: item.score[0])
        bbox = detection.location_data.relative_bounding_box
        height, width, _ = frame_bgr.shape

        x1 = max(int(bbox.xmin * width), 0)
        y1 = max(int(bbox.ymin * height), 0)
        x2 = min(int((bbox.xmin + bbox.width) * width), width)
        y2 = min(int((bbox.ymin + bbox.height) * height), height)
        if x2 <= x1 or y2 <= y1:
            return None

        return FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, score=float(detection.score[0]))


def crop_face(frame_bgr: Any, box: FaceBox) -> Any:
    return frame_bgr[box.y1 : box.y2, box.x1 : box.x2]
