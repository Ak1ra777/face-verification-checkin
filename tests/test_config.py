import os
from pathlib import Path
import unittest
from unittest.mock import patch

from app.config import PROJECT_ROOT, Settings


class SettingsTests(unittest.TestCase):
    def test_defaults_are_privacy_first(self):
        with patch.dict(os.environ, {}, clear=True):
            settings = Settings.from_env()

        self.assertIsNone(settings.database_url)
        self.assertFalse(settings.save_snapshots)
        self.assertEqual(settings.camera_index, 0)
        self.assertEqual(settings.threshold, 0.40)

    def test_environment_values_override_defaults(self):
        env = {
            "FACE_VERIFY_DATABASE_URL": "postgresql://user:pass@localhost/db",
            "FACE_VERIFY_MODEL_PATH": "custom/model.onnx",
            "FACE_VERIFY_CAMERA_INDEX": "3",
            "FACE_VERIFY_THRESHOLD": "0.35",
            "FACE_VERIFY_SAVE_SNAPSHOTS": "true",
        }

        with patch.dict(os.environ, env, clear=True):
            settings = Settings.from_env()

        self.assertEqual(settings.database_url, env["FACE_VERIFY_DATABASE_URL"])
        self.assertEqual(settings.model_path, PROJECT_ROOT / Path("custom/model.onnx"))
        self.assertEqual(settings.camera_index, 3)
        self.assertEqual(settings.threshold, 0.35)
        self.assertTrue(settings.save_snapshots)

    def test_require_database_url_fails_without_url(self):
        settings = Settings.from_env()
        settings = Settings(
            database_url=None,
            model_path=settings.model_path,
            face_data_dir=settings.face_data_dir,
        )

        with self.assertRaises(RuntimeError):
            settings.require_database_url()


if __name__ == "__main__":
    unittest.main()
