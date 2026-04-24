"""ArcFace ONNX embedding utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .matching import normalize_embedding


def preprocess_face_bgr(face_bgr: np.ndarray) -> np.ndarray:
    import cv2

    if face_bgr.size == 0:
        raise ValueError("Cannot preprocess an empty face crop")

    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (112, 112)).astype(np.float32)
    face_normalized = (face_resized - 127.5) / 128.0
    return face_normalized[np.newaxis, ...]


class ArcFaceEmbedder:
    """Runs an ArcFace-compatible ONNX model and returns normalized embeddings."""

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}. "
                "Place arcface.onnx there or set FACE_VERIFY_MODEL_PATH."
            )

        import onnxruntime as ort

        self.session = ort.InferenceSession(str(self.model_path))
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def embed_bgr(self, face_bgr: np.ndarray) -> np.ndarray:
        face_input = preprocess_face_bgr(face_bgr)
        embedding = self.session.run([self.output_name], {self.input_name: face_input})[0]
        return normalize_embedding(embedding.flatten())
