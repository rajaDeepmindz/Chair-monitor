import unittest

from PIL import Image

from zone_collage import build_zone_collage


class ZoneCollageTests(unittest.TestCase):
    def test_collage_tiles_zone_images_and_compacts_to_needed_columns(self):
        red_zone = Image.new("RGB", (20, 10), (255, 0, 0))
        blue_zone = Image.new("RGB", (10, 20), (0, 0, 255))

        collage = build_zone_collage(
            [
                ("Camera 1", "Raja", red_zone, None),
                ("Camera 2", "Desk B", blue_zone, "PRIMARY CAMERA: Camera 1"),
            ]
        )

        self.assertEqual(collage.size, (800, 260))
        self.assertEqual(collage.getpixel((200, 150)), (255, 0, 0))
        self.assertEqual(collage.getpixel((600, 150)), (0, 0, 255))

    def test_empty_collage_produces_a_valid_placeholder_image(self):
        collage = build_zone_collage([])

        self.assertEqual(collage.mode, "RGB")
        self.assertEqual(collage.size, (400, 260))


if __name__ == "__main__":
    unittest.main()
