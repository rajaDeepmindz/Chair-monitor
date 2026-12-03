import json
import tempfile
import unittest
from pathlib import Path

from zone_camera_priority import (
    is_zone_active_for_camera,
    load_zone_camera_priorities,
    preferred_camera_for_zone,
    save_zone_camera_priorities,
)


class ZoneCameraPriorityTests(unittest.TestCase):
    def setUp(self):
        self.camera_ids_by_label = {
            "raja chandan": {"camera-1", "camera-2"},
            "desk b": {"camera-2"},
        }

    def test_duplicate_label_is_shared_until_preferred_camera_is_selected(self):
        self.assertTrue(
            is_zone_active_for_camera(
                "Raja Chandan",
                "camera-1",
                {},
                self.camera_ids_by_label,
            )
        )
        priorities = {"raja chandan": "camera-1"}
        self.assertTrue(
            is_zone_active_for_camera(
                "RAJA CHANDAN",
                "camera-1",
                priorities,
                self.camera_ids_by_label,
            )
        )
        self.assertFalse(
            is_zone_active_for_camera(
                "Raja Chandan",
                "camera-2",
                priorities,
                self.camera_ids_by_label,
            )
        )
        self.assertIsNone(
            preferred_camera_for_zone(
                "Desk B",
                priorities,
                self.camera_ids_by_label,
            )
        )

    def test_stale_camera_priority_does_not_disable_all_zones(self):
        priorities = {"raja chandan": "deleted-camera"}

        self.assertIsNone(
            preferred_camera_for_zone(
                "Raja Chandan",
                priorities,
                self.camera_ids_by_label,
            )
        )
        self.assertTrue(
            is_zone_active_for_camera(
                "Raja Chandan",
                "camera-2",
                priorities,
                self.camera_ids_by_label,
            )
        )

    def test_priority_file_round_trips_normalized_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera_zone_priorities.json"

            save_zone_camera_priorities(path, {" Raja Chandan ": "camera-1"})

            self.assertEqual(
                load_zone_camera_priorities(path),
                {"raja chandan": "camera-1"},
            )

    def test_priority_file_rejects_malformed_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera_zone_priorities.json"
            path.write_text(
                json.dumps(
                    {"version": 1, "preferred_cameras": {" ": "camera-1"}}
                ),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                load_zone_camera_priorities(path)


if __name__ == "__main__":
    unittest.main()
