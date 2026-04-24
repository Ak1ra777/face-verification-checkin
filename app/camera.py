"""Camera helpers shared by enrollment and verification."""

from __future__ import annotations

from typing import Any


def open_camera(camera_index: int) -> Any:
    import cv2

    capture = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
    if not capture.isOpened():
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")
    return capture
