import math
from collections.abc import Sequence


MIN_KEYPOINT_CONFIDENCE = 0.25
MAX_SEATED_HIP_ANGLE_DEGREES = 160.0
MAX_SEATED_KNEE_ANGLE_DEGREES = 145.0
MAX_AREA_SEATED_HIP_ANGLE_DEGREES = 175.0
MAX_AREA_SEATED_KNEE_ANGLE_DEGREES = 165.0
MAX_KNEE_DROP_TO_TORSO_RATIO = 0.6

# COCO pose keypoint indices: shoulders, hips, knees, and ankles.
POSE_JOINTS = (
    (5, 11, 13, 15),
    (6, 12, 14, 16),
)


def is_sitting_pose(
    keypoints: Sequence[Sequence[float]],
    person_bounds: Sequence[float] | None = None,
    within_chair_area: bool = False,
) -> bool:
    if len(keypoints) < 17:
        return False

    minimum_confidence = 0.15 if within_chair_area else MIN_KEYPOINT_CONFIDENCE
    maximum_hip_angle = (
        MAX_AREA_SEATED_HIP_ANGLE_DEGREES
        if within_chair_area
        else MAX_SEATED_HIP_ANGLE_DEGREES
    )
    maximum_knee_angle = (
        MAX_AREA_SEATED_KNEE_ANGLE_DEGREES
        if within_chair_area
        else MAX_SEATED_KNEE_ANGLE_DEGREES
    )
    has_complete_side = False
    for shoulder_index, hip_index, knee_index, ankle_index in POSE_JOINTS:
        joints = (
            keypoints[shoulder_index],
            keypoints[hip_index],
            keypoints[knee_index],
            keypoints[ankle_index],
        )
        if any(
            len(joint) < 3
            or not all(math.isfinite(value) for value in joint[:3])
            or joint[2] < minimum_confidence
            for joint in joints
        ):
            continue
        has_complete_side = True

        shoulder, hip, knee, ankle = joints
        torso_length = math.dist(shoulder[:2], hip[:2])
        if torso_length <= 1:
            continue
        knee_drop = knee[1] - hip[1]
        if knee_drop > torso_length * MAX_KNEE_DROP_TO_TORSO_RATIO:
            continue

        hip_angle = _joint_angle(shoulder[:2], hip[:2], knee[:2])
        knee_angle = _joint_angle(hip[:2], knee[:2], ankle[:2])
        if (
            hip_angle is not None
            and knee_angle is not None
            and hip_angle <= maximum_hip_angle
            and knee_angle <= maximum_knee_angle
        ):
            return True

    if has_complete_side or person_bounds is None or len(person_bounds) < 4:
        return False

    bounds = person_bounds[:4]
    if not all(math.isfinite(value) for value in bounds):
        return False
    x1, y1, x2, y2 = bounds
    box_width = x2 - x1
    box_height = y2 - y1
    minimum_box_ratio = 0.55 if within_chair_area else 0.75
    minimum_torso_ratio = 0.35 if within_chair_area else 0.5
    if box_height <= 1 or box_width / box_height < minimum_box_ratio:
        return False

    visible_torso_joints = (
        keypoints[5],
        keypoints[6],
        keypoints[11],
        keypoints[12],
    )
    if any(
        len(joint) < 3
        or not all(math.isfinite(value) for value in joint[:3])
        or joint[2] < minimum_confidence
        for joint in visible_torso_joints
    ) or any(
        len(keypoints[index]) < 3
        or not math.isfinite(keypoints[index][2])
        or keypoints[index][2] >= MIN_KEYPOINT_CONFIDENCE
        for index in (13, 14)
    ):
        return False

    shoulder_center = (
        (keypoints[5][0] + keypoints[6][0]) / 2,
        (keypoints[5][1] + keypoints[6][1]) / 2,
    )
    hip_center = (
        (keypoints[11][0] + keypoints[12][0]) / 2,
        (keypoints[11][1] + keypoints[12][1]) / 2,
    )
    torso_length = math.dist(shoulder_center, hip_center)
    return torso_length / box_height >= minimum_torso_ratio


def _joint_angle(
    first: Sequence[float],
    vertex: Sequence[float],
    last: Sequence[float],
) -> float | None:
    first_vector = (first[0] - vertex[0], first[1] - vertex[1])
    last_vector = (last[0] - vertex[0], last[1] - vertex[1])
    first_length = math.hypot(*first_vector)
    last_length = math.hypot(*last_vector)
    if first_length <= 1 or last_length <= 1:
        return None
    cosine = (
        first_vector[0] * last_vector[0]
        + first_vector[1] * last_vector[1]
    ) / (first_length * last_length)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
