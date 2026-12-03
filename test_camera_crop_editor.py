import unittest
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from multi_camera_chair_monitor import CameraState, MultiCameraChairMonitor
from seat_reporting import new_daily_report


class CameraCropEditorTests(unittest.TestCase):
    def setUp(self):
        self.camera = CameraState(
            id="camera-1",
            name="Front",
            source="rtsp://example/stream",
            enabled=True,
            zones_path=Path("zones.json"),
            report_path=Path("report.json"),
            zones=[],
            report=new_daily_report(date(2026, 12, 3), []),
            seats={},
        )
        self.camera.display_geometry = (0, 0, 100, 100, 100, 100)
        self.monitor = MultiCameraChairMonitor.__new__(MultiCameraChairMonitor)
        self.monitor.crop_editor_camera_id = self.camera.id

    def _event(self, x, y):
        return SimpleNamespace(x=x, y=y)

    def test_clicking_vertices_connects_and_closes_polygon_at_first_point(self):
        vertices = ((10, 10), (80, 10), (10, 80))
        with patch.object(self.monitor, "_render_crop_editor_preview"):
            for x, y in vertices:
                self.monitor.begin_zone_drag(self.camera, self._event(x, y))
                self.monitor.finish_zone_drag(self.camera, self._event(x, y))
            self.monitor.begin_zone_drag(self.camera, self._event(10, 10))

        self.assertTrue(self.camera.crop_draft_closed)
        self.assertEqual(
            self.camera.crop_draft_polygon,
            ((0.1, 0.1), (0.8, 0.1), (0.1, 0.8)),
        )

    def test_dragging_freehand_closes_polygon_on_release(self):
        with patch.object(self.monitor, "_render_crop_editor_preview"):
            self.monitor.begin_zone_drag(self.camera, self._event(10, 10))
            self.monitor.update_zone_drag(self.camera, self._event(80, 10))
            self.monitor.update_zone_drag(self.camera, self._event(10, 80))
            self.monitor.finish_zone_drag(self.camera, self._event(10, 80))

        self.assertTrue(self.camera.crop_draft_closed)
        self.assertEqual(len(self.camera.crop_draft_polygon), 3)


if __name__ == "__main__":
    unittest.main()
