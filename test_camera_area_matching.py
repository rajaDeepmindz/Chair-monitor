import unittest

from multi_camera_chair_monitor import _person_overlaps_zone


class CameraAreaMatchingTests(unittest.TestCase):
    def setUp(self):
        self.zone = {
            "name": "desk",
            "bounds": (0.1, 0.2, 0.3, 0.8),
        }

    def test_matches_person_with_significant_overlap_even_if_center_is_outside(self):
        self.assertTrue(
            _person_overlaps_zone(
                (40, 30, 100, 70),
                self.zone,
                200,
                100,
            )
        )

    def test_does_not_match_person_far_from_the_chair_area(self):
        self.assertFalse(
            _person_overlaps_zone(
                (80, 30, 120, 70),
                self.zone,
                200,
                100,
            )
        )


if __name__ == "__main__":
    unittest.main()
