import unittest

import numpy as np

from multi_camera_chair_monitor import (
    accumulate_seated_heatmap,
    apply_seated_heatmap,
)


class SeatedHeatmapTests(unittest.TestCase):
    def test_accumulates_only_valid_person_regions_and_clips_at_frame_edges(self):
        heatmap = np.zeros((40, 60), dtype=np.float32)

        accumulate_seated_heatmap(
            heatmap,
            [
                (0, 0, 4, 4),
                (30, 15, 20, 25),
                (float("nan"), 1, 10, 10),
            ],
        )

        self.assertGreater(heatmap[2, 2], 0)
        self.assertGreater(heatmap[0, 0], 0)
        self.assertGreater(np.count_nonzero(heatmap), 1)

    def test_overlay_colors_activity_without_mutating_the_source_frame(self):
        frame = np.full((20, 20, 3), 100, dtype=np.uint8)
        heatmap = np.zeros((20, 20), dtype=np.float32)
        heatmap[10, 10] = 4
        original = frame.copy()

        result = apply_seated_heatmap(frame, heatmap)

        self.assertFalse(np.array_equal(result[10, 10], frame[10, 10]))
        np.testing.assert_array_equal(result[0, 0], frame[0, 0])
        np.testing.assert_array_equal(frame, original)

    def test_heatmap_gradient_is_red_yellow_green_by_activity(self):
        frame = np.full((10, 10, 3), 100, dtype=np.uint8)
        heatmap = np.zeros((10, 10), dtype=np.float32)
        heatmap[2, 2] = 1
        heatmap[5, 5] = 5
        heatmap[8, 8] = 10

        result = apply_seated_heatmap(frame, heatmap)
        low_activity = result[2, 2]
        medium_activity = result[5, 5]
        high_activity = result[8, 8]

        self.assertGreater(low_activity[2], low_activity[1])
        self.assertGreater(medium_activity[1], medium_activity[0])
        self.assertGreater(medium_activity[2], medium_activity[0])
        self.assertGreater(high_activity[1], high_activity[2])


if __name__ == "__main__":
    unittest.main()
