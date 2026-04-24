"""Runtime configuration for the face verification demo.

All sensitive values must come from environment variables. This keeps the
repository publishable and prevents accidental commits of database passwords.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "app" / "models" / "arcface.onnx"
DEFAULT_FACE_DATA_DIR = PROJECT_ROOT / "data" / "faces"


def _path_from_env(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if not raw:
        return default
    path = Path(raw).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _int_from_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    return default if raw in (None, "") else int(raw)


def _float_from_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    return default if raw in (None, "") else float(raw)


def _bool_from_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings loaded from the environment."""

    database_url: str | None
    model_path: Path
    face_data_dir: Path
    camera_index: int = 0
    threshold: float = 0.40
    match_seconds: float = 3.0
    frame_fps: float = 10.0
    detection_confidence: float = 0.60
    save_snapshots: bool = False

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            database_url=os.getenv("FACE_VERIFY_DATABASE_URL"),
            model_path=_path_from_env("FACE_VERIFY_MODEL_PATH", DEFAULT_MODEL_PATH),
            face_data_dir=_path_from_env("FACE_VERIFY_FACE_DATA_DIR", DEFAULT_FACE_DATA_DIR),
            camera_index=_int_from_env("FACE_VERIFY_CAMERA_INDEX", 0),
            threshold=_float_from_env("FACE_VERIFY_THRESHOLD", 0.40),
            match_seconds=_float_from_env("FACE_VERIFY_MATCH_SECONDS", 3.0),
            frame_fps=_float_from_env("FACE_VERIFY_FRAME_FPS", 10.0),
            detection_confidence=_float_from_env("FACE_VERIFY_DETECTION_CONFIDENCE", 0.60),
            save_snapshots=_bool_from_env("FACE_VERIFY_SAVE_SNAPSHOTS", False),
        )

    def with_overrides(
        self,
        *,
        camera_index: int | None = None,
        threshold: float | None = None,
        match_seconds: float | None = None,
        frame_fps: float | None = None,
        save_snapshots: bool | None = None,
    ) -> "Settings":
        return replace(
            self,
            camera_index=self.camera_index if camera_index is None else camera_index,
            threshold=self.threshold if threshold is None else threshold,
            match_seconds=self.match_seconds if match_seconds is None else match_seconds,
            frame_fps=self.frame_fps if frame_fps is None else frame_fps,
            save_snapshots=self.save_snapshots if save_snapshots is None else save_snapshots,
        )

    def require_database_url(self) -> str:
        if not self.database_url:
            raise RuntimeError(
                "FACE_VERIFY_DATABASE_URL is required. Copy .env.example to .env "
                "and set a PostgreSQL connection string."
            )
        return self.database_url
