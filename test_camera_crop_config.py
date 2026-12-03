import json
import tempfile
import unittest
from pathlib import Path

from camera_crop_config import (
    load_camera_crops,
    normalized_crop_polygon,
    polygon_pixel_bounds,
    polygon_pixel_points,
    save_camera_crops,
    validate_crop_polygon,
)


class CameraCropConfigTests(unittest.TestCase):
    def test_missing_crop_file_has_no_polygons(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera_crop_areas.json"

            self.assertEqual(load_camera_crops(path), {})

    def test_camera_crops_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera_crop_areas.json"
            crops = {
                "camera-1": ((0.1, 0.2), (0.9, 0.2), (0.8, 0.8), (0.2, 0.9)),
                "camera-2": ((0.0, 0.1), (0.5, 0.3), (0.4, 0.9)),
            }

            save_camera_crops(path, crops)

            self.assertEqual(load_camera_crops(path), crops)

    def test_legacy_rectangle_crop_migrates_to_polygon(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "camera_crop_areas.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "crops": {"camera-1": [0.1, 0.2, 0.9, 0.8]},
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(
                load_camera_crops(path)["camera-1"],
                ((0.1, 0.2), (0.9, 0.2), (0.9, 0.8), (0.1, 0.8)),
            )

    def test_polygon_maps_between_normalized_and_frame_coordinates(self):
        polygon = validate_crop_polygon(((0.1, 0.2), (0.9, 0.2), (0.1, 0.8)))

        self.assertEqual(
            polygon_pixel_points(polygon, 100, 50),
            ((10, 10), (90, 10), (10, 40)),
        )
        self.assertEqual(polygon_pixel_bounds(polygon, 100, 50), (10, 10, 91, 41))
        self.assertEqual(
            normalized_crop_polygon([(10, 10), (90, 10), (10, 40)], 100, 50),
            polygon,
        )

    def test_crop_validation_rejects_degenerate_or_out_of_range_polygons(self):
        for polygon in (
            ((0.1, 0.1), (0.5, 0.5), (0.9, 0.9)),
            ((0.1, 0.1), (0.5, 0.5), (0.1, 0.1)),
            ((0.1, 0.1), (0.5, 0.5), (1.1, 0.9)),
            ((0.1, 0.1), (float("nan"), 0.5), (0.9, 0.9)),
        ):
            with self.subTest(polygon=polygon), self.assertRaises(ValueError):
                validate_crop_polygon(polygon)


if __name__ == "__main__":
    unittest.main()
