"""Webcam enrollment entrypoint.

Run from the repository root:
    python -m app.enroll --camera-index 0
"""

from __future__ import annotations

import argparse
import cv2
import numpy as np
import re
from pathlib import Path

from .camera import open_camera
from .config import Settings
from .db import PostgresEmbeddingStore
from .detector import MediaPipeFaceDetector, crop_face
from .face_model import ArcFaceEmbedder


IDENTITY_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enroll a face from a webcam frame.")
    parser.add_argument("--camera-index", type=int, help="OpenCV camera index.")
    parser.add_argument("--user-id", help="Stable identity ID to enroll.")
    parser.add_argument("--name", default="Unknown", help="Display name stored in the DB.")
    parser.add_argument("--capture-key", default="c", help="Key used to capture a face.")
    parser.add_argument("--exit-key", default="q", help="Key used to quit.")
    parser.add_argument(
        "--save-snapshot",
        action="store_true",
        help="Save local face crop and embedding under data/faces. Off by default.",
    )
    return parser.parse_args()


def validate_identity(raw_user_id: str) -> str:
    user_id = raw_user_id.strip()
    if not IDENTITY_PATTERN.fullmatch(user_id):
        raise ValueError("User ID must be 1-64 chars: letters, numbers, dot, underscore, hyphen")
    return user_id


def next_sample_paths(face_data_dir: Path, user_id: str) -> tuple[Path, Path]:
    user_dir = face_data_dir / user_id
    user_dir.mkdir(parents=True, exist_ok=True)

    index = 0
    while True:
        image_path = user_dir / f"{index}.jpg"
        embedding_path = user_dir / f"{index}.npy"
        if not image_path.exists() and not embedding_path.exists():
            return image_path, embedding_path
        index += 1


def resolve_identity(cli_user_id: str | None) -> str:
    if cli_user_id:
        return validate_identity(cli_user_id)
    return validate_identity(input("\nEnter user ID to enroll: "))


def main() -> int:
    args = parse_args()
    settings = Settings.from_env().with_overrides(
        camera_index=args.camera_index,
        save_snapshots=True if args.save_snapshot else None,
    )

    store = PostgresEmbeddingStore(settings.require_database_url())
    embedder = ArcFaceEmbedder(settings.model_path)
    detector = MediaPipeFaceDetector(settings.detection_confidence)
    capture = open_camera(settings.camera_index)

    print(
        f"Enrollment running on camera {settings.camera_index}. "
        f"Press '{args.capture_key}' to capture, '{args.exit_key}' to quit."
    )

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Failed to grab frame")
                break

            box = detector.detect_primary(frame)
            if box:
                cv2.rectangle(frame, (box.x1, box.y1), (box.x2, box.y2), (0, 255, 0), 2)

            cv2.imshow("Enroll", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(args.exit_key):
                break

            if key != ord(args.capture_key):
                continue

            if not box:
                print("No face detected; try again.")
                continue

            face = crop_face(frame, box)
            embedding = embedder.embed_bgr(face)
            user_id = resolve_identity(args.user_id)
            image_path: Path | None = None

            if settings.save_snapshots:
                image_path, embedding_path = next_sample_paths(settings.face_data_dir, user_id)
                np.save(embedding_path, embedding)
                cv2.imwrite(str(image_path), face)
                print(f"Saved local snapshot: {image_path}")
                print(f"Saved local embedding: {embedding_path}")

            store.insert_user_and_embedding(
                user_id=user_id,
                name=args.name,
                embedding=embedding,
                image_path=str(image_path) if image_path else None,
            )
            print(f"Enrolled identity '{user_id}'")
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
