import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from camera_config import (
    CameraConfig,
    load_camera_configs,
    save_camera_configs,
    validate_camera_details,
)


class CameraConfigTests(unittest.TestCase):
    def test_imports_defaults_only_when_json_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "camera_sources.json"
            initial = load_camera_configs(
                path,
                ["rtsp://camera/first", "rtsp://camera/second"],
            )
            restored = load_camera_configs(path, ["rtsp://camera/changed"])
            if os.name == "posix":
                file_mode = stat.S_IMODE(path.stat().st_mode)

        self.assertEqual([camera.name for camera in initial], ["Camera 1", "Camera 2"])
        self.assertEqual(
            [camera.url for camera in restored],
            ["rtsp://camera/first", "rtsp://camera/second"],
        )
        self.assertTrue(all(camera.enabled for camera in restored))
        if os.name == "posix":
            self.assertEqual(file_mode, 0o600)

    def test_empty_json_camera_list_is_valid(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "camera_sources.json"
            save_camera_configs(path, [])

            restored = load_camera_configs(path, ["rtsp://camera/ignored"])

        self.assertEqual(restored, [])

    def test_rejects_duplicate_names_and_non_rtsp_urls(self):
        with self.assertRaisesRegex(ValueError, "names must be unique"):
            save_camera_configs(
                Path("unused.json"),
                [
                    CameraConfig("camera-a", "Front", "rtsp://camera/front"),
                    CameraConfig("camera-b", "front", "rtsp://camera/side"),
                ],
            )

        with self.assertRaisesRegex(ValueError, "rtsp://"):
            validate_camera_details("Front", "http://camera/front")

    def test_malformed_json_fails_without_exposing_a_url(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "camera_sources.json"
            path.write_text(
                json.dumps({"version": 1, "cameras": [{"url": "secret-value"}]}),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError) as caught:
                load_camera_configs(path, [])

        self.assertNotIn("secret-value", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
