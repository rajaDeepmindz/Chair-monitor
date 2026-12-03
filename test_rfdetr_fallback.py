import unittest
from types import SimpleNamespace

import numpy as np

from multi_camera_chair_monitor import (
    MultiCameraChairMonitor,
    _inference_profile,
    _offset_pose_keypoints,
    _padded_crop_bounds,
    _polygon_inference_crop,
    _rfdetr_person_candidates,
)


class RFDETRFallbackTests(unittest.TestCase):
    def setUp(self):
        self.zone = {
            "name": "chair",
            "bounds": (0.1, 0.1, 0.3, 0.4),
        }

    def test_cpu_profile_scales_sampling_gap_and_fallback_for_camera_count(self):
        profile = _inference_profile(cuda_available=False, enabled_camera_count=3)
        larger_profile = _inference_profile(
            cuda_available=False,
            enabled_camera_count=8,
        )

        self.assertEqual(profile.imgsz, 640)
        self.assertEqual(profile.max_sample_gap_seconds, 30)
        self.assertEqual(profile.rfdetr_fallback_interval_seconds, 30)
        self.assertTrue(profile.cpu_optimized)
        self.assertEqual(larger_profile.max_sample_gap_seconds, 55)
        self.assertEqual(larger_profile.rfdetr_fallback_interval_seconds, 80)

    def test_cuda_profile_preserves_high_detail_and_frequent_fallback(self):
        profile = _inference_profile(cuda_available=True, enabled_camera_count=3)

        self.assertEqual(profile.imgsz, 960)
        self.assertEqual(profile.max_sample_gap_seconds, 3.0)
        self.assertEqual(profile.rfdetr_fallback_interval_seconds, 0.75)
        self.assertFalse(profile.cpu_optimized)

    def test_selects_unmatched_person_boxes_overlapping_a_chair_zone(self):
        detections = SimpleNamespace(
            class_id=np.array([0, 1, 0]),
            xyxy=np.array(
                [
                    [15, 15, 45, 75],
                    [16, 16, 44, 74],
                    [70, 70, 90, 95],
                ],
                dtype=np.float32,
            ),
        )

        candidates = _rfdetr_person_candidates(
            detections,
            person_class_id=0,
            zones=[self.zone],
            pose_bounds=[(16, 16, 44, 74)],
            frame_width=100,
            frame_height=100,
        )

        self.assertEqual(candidates, [])

    def test_keeps_person_candidate_when_pose_model_missed_it(self):
        detections = SimpleNamespace(
            class_id=np.array([0, 1]),
            xyxy=np.array(
                [
                    [15, 15, 45, 75],
                    [70, 70, 90, 95],
                ],
                dtype=np.float32,
            ),
        )

        candidates = _rfdetr_person_candidates(
            detections,
            person_class_id=0,
            zones=[self.zone],
            pose_bounds=[],
            frame_width=100,
            frame_height=100,
        )

        self.assertEqual(candidates, [(15.0, 15.0, 45.0, 75.0)])

    def test_crop_detection_coordinates_are_translated_to_full_frame(self):
        detections = SimpleNamespace(
            class_id=np.array([0]),
            xyxy=np.array([[5, 5, 25, 45]], dtype=np.float32),
        )
        candidates = _rfdetr_person_candidates(
            detections,
            person_class_id=0,
            zones=[{"name": "chair", "bounds": (0.25, 0.25, 0.55, 0.7)}],
            pose_bounds=[],
            frame_width=100,
            frame_height=100,
            offset_x=20,
            offset_y=20,
        )

        self.assertEqual(candidates, [(25.0, 25.0, 45.0, 65.0)])
        self.assertEqual(
            _offset_pose_keypoints([[1.0, 2.0, 0.9]], 20, 30),
            [[21.0, 32.0, 0.9]],
        )

    def test_polygon_roi_rejects_boxes_in_masked_corners(self):
        detections = SimpleNamespace(
            class_id=np.array([0]),
            xyxy=np.array([[60, 60, 80, 80]], dtype=np.float32),
        )

        candidates = _rfdetr_person_candidates(
            detections,
            person_class_id=0,
            zones=[{"name": "chair", "bounds": (0.0, 0.0, 1.0, 1.0)}],
            pose_bounds=[],
            frame_width=100,
            frame_height=100,
            offset_x=10,
            offset_y=10,
            crop_polygon=((0.1, 0.1), (0.9, 0.1), (0.1, 0.9)),
        )

        self.assertEqual(candidates, [])

    def test_polygon_crop_masks_pixels_outside_its_boundary(self):
        frame = np.full((100, 100, 3), 200, dtype=np.uint8)
        polygon = ((0.1, 0.1), (0.9, 0.1), (0.1, 0.9))

        cropped, left, top = _polygon_inference_crop(frame, polygon)

        self.assertEqual((left, top), (10, 10))
        self.assertEqual(cropped.shape, (81, 81, 3))
        self.assertEqual(cropped[20, 20].tolist(), [200, 200, 200])
        self.assertEqual(cropped[60, 60].tolist(), [0, 0, 0])

    def test_padded_crop_stays_inside_frame(self):
        self.assertEqual(
            _padded_crop_bounds((0, 0, 20, 20), 100, 100),
            (0, 0, 23, 23),
        )
        self.assertIsNone(_padded_crop_bounds((5, 5, 5, 20), 100, 100))

    def test_pose_refinement_accepts_sitting_and_rejects_standing(self):
        class FakeModel:
            def __init__(self, standing):
                keypoints = [[0.0, 0.0, 0.0] for _ in range(17)]
                points = (
                    ((20, 5), (20, 15), (20, 25), (20, 35))
                    if standing
                    else ((20, 10), (20, 20), (30, 20), (30, 30))
                )
                for index, point in zip((5, 11, 13, 15), points):
                    keypoints[index] = [*point, 0.9]
                self.result = SimpleNamespace(
                    boxes=[
                        SimpleNamespace(
                            xyxy=np.array([[6, 10, 42, 45]], dtype=np.float32)
                        )
                    ],
                    keypoints=SimpleNamespace(
                        data=np.array([keypoints], dtype=np.float32)
                    ),
                )

            def predict(self, _crop, **_kwargs):
                return [self.result]

        zone = {"name": "chair", "bounds": (0.0, 0.0, 1.0, 1.0)}
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        candidate = (10, 10, 50, 80)

        sitting_monitor = MultiCameraChairMonitor.__new__(
            MultiCameraChairMonitor
        )
        sitting_monitor.model = FakeModel(standing=False)
        self.assertEqual(
            sitting_monitor._pose_refine_rfdetr_candidate(
                frame,
                candidate,
                [zone],
            ),
            [(10.0, 10.0, 46.0, 45.0)],
        )

        standing_monitor = MultiCameraChairMonitor.__new__(
            MultiCameraChairMonitor
        )
        standing_monitor.model = FakeModel(standing=True)
        self.assertEqual(
            standing_monitor._pose_refine_rfdetr_candidate(
                frame,
                candidate,
                [zone],
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
