import unittest

from chair_zone_geometry import move_bounds, resize_bounds


class ChairZoneGeometryTests(unittest.TestCase):
    def test_move_keeps_zone_inside_the_frame(self):
        bounds = move_bounds((100, 80, 200, 180), 1000, -200, 640, 480)

        self.assertEqual(bounds, (540, 0, 640, 100))

    def test_resize_clamps_to_frame_and_preserves_minimum_size(self):
        bounds = resize_bounds((100, 100, 200, 200), "se", 900, 700, 640, 480)
        minimum_bounds = resize_bounds(
            (100, 100, 200, 200),
            "nw",
            250,
            250,
            640,
            480,
        )

        self.assertEqual(bounds, (100, 100, 640, 480))
        self.assertEqual(minimum_bounds, (190, 190, 200, 200))


if __name__ == "__main__":
    unittest.main()
