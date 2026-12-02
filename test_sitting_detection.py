import unittest

from sitting_detection import is_sitting_pose


def _pose(
    shoulder: tuple[float, float],
    hip: tuple[float, float],
    knee: tuple[float, float],
    ankle: tuple[float, float],
    confidence: float = 0.9,
) -> list[list[float]]:
    keypoints = [[0.0, 0.0, 0.0] for _ in range(17)]
    for index, point in zip((5, 11, 13, 15), (shoulder, hip, knee, ankle)):
        keypoints[index] = [*point, confidence]
    return keypoints


class SittingDetectionTests(unittest.TestCase):
    def test_counts_a_seated_pose(self):
        pose = _pose((40, 30), (40, 50), (60, 50), (60, 70))

        self.assertTrue(is_sitting_pose(pose))

    def test_counts_a_seated_pose_leaning_forward_over_a_desk(self):
        pose = _pose(
            (609.9, 230.2),
            (586.3, 302.1),
            (558.8, 324.4),
            (554.2, 361.8),
        )

        self.assertTrue(is_sitting_pose(pose))

    def test_counts_a_seated_pose_inside_a_configured_chair_area(self):
        pose = _pose((0, 0), (10, 0), (20, 1), (10, 21))

        self.assertFalse(is_sitting_pose(pose))
        self.assertTrue(is_sitting_pose(pose, within_chair_area=True))

    def test_does_not_count_standing_pose_inside_a_chair_area(self):
        pose = _pose((40, 20), (40, 40), (40, 60), (40, 80))

        self.assertFalse(is_sitting_pose(pose, within_chair_area=True))

    def test_counts_a_seated_pose_with_legs_occluded_by_a_desk(self):
        pose = [[0.0, 0.0, 0.0] for _ in range(17)]
        pose[5] = [419.3, 201.7, 0.98]
        pose[6] = [372.5, 199.0, 0.96]
        pose[11] = [406.8, 269.2, 0.70]
        pose[12] = [375.1, 265.2, 0.64]
        pose[13] = [374.2, 269.5, 0.17]
        pose[14] = [345.6, 265.0, 0.11]
        pose[15] = [362.3, 284.3, 0.05]
        pose[16] = [349.1, 279.2, 0.03]

        self.assertTrue(is_sitting_pose(pose, (344.0, 154.0, 441.0, 258.0)))

    def test_does_not_count_a_partial_standing_pose_as_seated(self):
        pose = _pose((40, 20), (40, 40), (40, 60), (40, 80))
        pose[13][2] = 0.1
        pose[14][2] = 0.1
        pose[15][2] = 0.1
        pose[16][2] = 0.1

        self.assertFalse(is_sitting_pose(pose, (15, 0, 65, 100)))

    def test_rejects_standing_pose(self):
        pose = _pose((40, 20), (40, 40), (40, 60), (40, 80))

        self.assertFalse(is_sitting_pose(pose))

    def test_rejects_crouched_pose(self):
        pose = _pose((40, 30), (40, 50), (55, 65), (70, 60))

        self.assertFalse(is_sitting_pose(pose))

    def test_rejects_poses_with_unreliable_required_joints(self):
        pose = _pose((40, 30), (40, 50), (60, 50), (60, 70), confidence=0.1)

        self.assertFalse(is_sitting_pose(pose))

    def test_rejects_incomplete_or_degenerate_keypoints(self):
        self.assertFalse(is_sitting_pose([]))
        pose = _pose((40, 30), (40, 50), (40, 50), (60, 70))

        self.assertFalse(is_sitting_pose(pose))


if __name__ == "__main__":
    unittest.main()
