import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from multi_camera_chair_monitor import (
    CameraState,
    MultiCameraChairMonitor,
    SeatState,
)
from seat_reporting import new_daily_report


class CameraOverlayTests(unittest.TestCase):
    def test_overlay_always_shows_chair_label_and_daily_seated_total(self):
        zone_name = "Desk A"
        camera = CameraState(
            id="camera-1",
            name="Front",
            source="rtsp://example/stream",
            enabled=True,
            zones_path=Path("zones.json"),
            report_path=Path("report.json"),
            zones=[{"name": zone_name, "bounds": (0.1, 0.5, 0.5, 0.9)}],
            report=new_daily_report(date(2026, 12, 3), [zone_name]),
            seats={zone_name: SeatState()},
        )
        camera.report["seats"][zone_name] = 3661
        monitor = MultiCameraChairMonitor.__new__(MultiCameraChairMonitor)
        monitor.crop_editor_camera_id = None

        with patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
            monitor._prepare_display_image(
                camera,
                np.zeros((360, 640, 3), dtype=np.uint8),
                640,
                360,
            )

        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertIn(zone_name, labels)
        self.assertIn("01:01:01", labels)
        name_scale = next(
            call.args[4]
            for call in put_text.call_args_list
            if call.args[1] == zone_name
        )
        total_scale = next(
            call.args[4]
            for call in put_text.call_args_list
            if call.args[1] == "01:01:01"
        )
        self.assertEqual(name_scale, total_scale)
        for scale in (name_scale, total_scale):
            glyph_height = cv2.getTextSize(
                zone_name,
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                1,
            )[0][1]
            self.assertEqual(glyph_height, 9)

    def test_saved_crop_is_visible_on_preview_with_outside_area_dimmed(self):
        zone_name = "Desk A"
        camera = CameraState(
            id="camera-1",
            name="Front",
            source="rtsp://example/stream",
            enabled=True,
            zones_path=Path("zones.json"),
            report_path=Path("report.json"),
            zones=[{"name": zone_name, "bounds": (0.1, 0.5, 0.5, 0.9)}],
            report=new_daily_report(date(2026, 12, 3), [zone_name]),
            seats={zone_name: SeatState()},
            crop_polygon=((0.25, 0.25), (0.75, 0.25), (0.25, 0.75)),
        )
        monitor = MultiCameraChairMonitor.__new__(MultiCameraChairMonitor)
        monitor.crop_editor_camera_id = None

        image, _, _ = monitor._prepare_display_image(
            camera,
            np.full((100, 100, 3), 200, dtype=np.uint8),
            100,
            100,
        )
        preview = np.asarray(image)

        self.assertEqual(preview[10, 10].tolist(), [70, 70, 70])
        self.assertEqual(preview[65, 30].tolist(), [200, 200, 200])
        self.assertEqual(preview[65, 65].tolist(), [70, 70, 70])


if __name__ == "__main__":
    unittest.main()
