import tempfile
import unittest
from pathlib import Path

from camera_source_config import load_camera_sources


class CameraSourceConfigTests(unittest.TestCase):
    def test_missing_camera_sources_allows_empty_ui_configuration(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            env_path = Path(temporary_directory) / ".env"

            sources = load_camera_sources(env_path, {})

        self.assertEqual(sources, [])

    def test_reads_repeated_legacy_keys_as_separate_sources(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            env_path = Path(temporary_directory) / ".env"
            env_path.write_text(
                "CCTV_RTSP_URL=rtsp://camera/first\n"
                "CCTV_RTSP_URL=rtsp://camera/second\n",
                encoding="utf-8",
            )

            sources = load_camera_sources(env_path, {})

        self.assertEqual(
            sources,
            ["rtsp://camera/first", "rtsp://camera/second"],
        )

    def test_numbered_environment_variables_override_file_values_in_order(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            env_path = Path(temporary_directory) / ".env"
            env_path.write_text("CCTV_RTSP_URL=rtsp://camera/file\n", encoding="utf-8")

            sources = load_camera_sources(
                env_path,
                {
                    "CCTV_RTSP_URL_2": "rtsp://camera/second",
                    "CCTV_RTSP_URL_1": "rtsp://camera/first",
                },
            )

        self.assertEqual(
            sources,
            ["rtsp://camera/first", "rtsp://camera/second"],
        )

    def test_empty_environment_default_does_not_hide_file_values(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            env_path = Path(temporary_directory) / ".env"
            env_path.write_text(
                "CCTV_RTSP_URL=rtsp://camera/first\n"
                "CCTV_RTSP_URL=rtsp://camera/second\n",
                encoding="utf-8",
            )

            sources = load_camera_sources(env_path, {"CCTV_RTSP_URL": ""})

        self.assertEqual(
            sources,
            ["rtsp://camera/first", "rtsp://camera/second"],
        )


if __name__ == "__main__":
    unittest.main()
