"""Webcam verification entrypoint.

Run from the repository root:
    python -m app.verify --camera-index 0
"""

from __future__ import annotations

import argparse
import time

import cv2

from .camera import open_camera
from .config import Settings
from .db import PostgresEmbeddingStore
from .detector import MediaPipeFaceDetector, crop_face
from .face_model import ArcFaceEmbedder
from .matching import VerificationTracker, match_identity


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify a live face from a webcam.")
    parser.add_argument("--camera-index", type=int, help="OpenCV camera index.")
    parser.add_argument("--threshold", type=float, help="Cosine distance threshold.")
    parser.add_argument("--match-seconds", type=float, help="Stable match duration.")
    parser.add_argument("--frame-fps", type=float, help="Frame rate cap; 0 disables capping.")
    parser.add_argument("--exit-key", default="q", help="Key used to quit.")
    return parser.parse_args()


def message_for_result(identity: str | None, verified: bool, remaining_seconds: float) -> str:
    if identity is None:
        return "No match"
    if verified:
        return f"VERIFIED: {identity}"
    return f"Hold still: {identity} ({remaining_seconds:.1f}s)"


def main() -> int:
    args = parse_args()
    settings = Settings.from_env().with_overrides(
        camera_index=args.camera_index,
        threshold=args.threshold,
        match_seconds=args.match_seconds,
        frame_fps=args.frame_fps,
    )

    store = PostgresEmbeddingStore(settings.require_database_url())
    known = store.load_all_embeddings()
    if not known:
        raise RuntimeError("No embeddings found. Enroll a user first.")

    embedder = ArcFaceEmbedder(settings.model_path)
    detector = MediaPipeFaceDetector(settings.detection_confidence)
    tracker = VerificationTracker(settings.match_seconds)
    capture = open_camera(settings.camera_index)

    frame_delay = 1.0 / settings.frame_fps if settings.frame_fps > 0 else 0.0
    print(
        f"Verifier running with {sum(len(v) for v in known.values())} embeddings "
        f"across {len(known)} users. Press '{args.exit_key}' to quit."
    )

    try:
        while True:
            started_at = time.time()
            ok, frame = capture.read()
            if not ok:
                print("Failed to grab frame")
                break

            message = "No face"
            score_text = "best d=--"
            color = (255, 255, 255)

            box = detector.detect_primary(frame)
            if box:
                face = crop_face(frame, box)
                live_embedding = embedder.embed_bgr(face)
                result = match_identity(live_embedding, known, settings.threshold)
                state = tracker.update(result)
                message = message_for_result(
                    state.identity,
                    state.verified,
                    state.remaining_seconds,
                )
                score_text = f"best d={result.distance:.3f}"
                color = (0, 255, 0) if state.verified else (0, 255, 255)
                if not result.accepted:
                    color = (0, 0, 255)
                cv2.rectangle(frame, (box.x1, box.y1), (box.x2, box.y2), color, 2)
            else:
                tracker.reset()

            overlay = frame.copy()
            cv2.rectangle(overlay, (20, 20), (620, 88), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)
            cv2.putText(frame, message, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(
                frame,
                score_text,
                (30, 112),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )

            cv2.imshow("Verifier", frame)
            if cv2.waitKey(1) & 0xFF == ord(args.exit_key):
                break

            if frame_delay:
                time.sleep(max(0.0, frame_delay - (time.time() - started_at)))
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
