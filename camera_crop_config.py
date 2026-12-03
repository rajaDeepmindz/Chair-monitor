import json
import math
import os
import tempfile
from pathlib import Path
from typing import TypeAlias

CropPoint: TypeAlias = tuple[float, float]
CropPolygon: TypeAlias = tuple[CropPoint, ...]


def load_camera_crops(path: Path) -> dict[str, CropPolygon]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read camera crop settings from {path}.") from error
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid camera crop settings in {path}.")

    version = payload.get("version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version not in {1, 2}
        or not isinstance(payload.get("crops"), dict)
    ):
        raise ValueError(f"Invalid camera crop settings in {path}.")

    crops: dict[str, CropPolygon] = {}
    for camera_id, raw_crop in payload["crops"].items():
        if not isinstance(camera_id, str) or not camera_id:
            raise ValueError(f"Invalid camera ID in crop settings: {path}.")
        crops[camera_id] = (
            _rectangle_to_polygon(raw_crop)
            if version == 1
            else validate_crop_polygon(raw_crop)
        )
    return crops


def save_camera_crops(path: Path, crops: dict[str, CropPolygon]) -> None:
    payload = {
        "version": 2,
        "crops": {
            camera_id: [list(point) for point in validate_crop_polygon(polygon)]
            for camera_id, polygon in crops.items()
            if isinstance(camera_id, str) and camera_id
        },
    }
    if len(payload["crops"]) != len(crops):
        raise ValueError("Camera crop settings contain an invalid camera ID.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(payload, temporary_file, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def validate_crop_polygon(raw_polygon: object) -> CropPolygon:
    if not isinstance(raw_polygon, (list, tuple)) or len(raw_polygon) < 3:
        raise ValueError("Camera crop polygons must contain at least three points.")

    points: list[CropPoint] = []
    for raw_point in raw_polygon:
        if (
            not isinstance(raw_point, (list, tuple))
            or len(raw_point) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in raw_point
            )
        ):
            raise ValueError("Crop polygon points must be finite x/y pairs from 0 to 1.")
        try:
            x, y = (float(value) for value in raw_point)
        except (OverflowError, TypeError, ValueError) as error:
            raise ValueError(
                "Crop polygon points must be finite x/y pairs from 0 to 1."
            ) from error
        if not math.isfinite(x) or not math.isfinite(y) or not 0 <= x <= 1 or not 0 <= y <= 1:
            raise ValueError("Crop polygon points must be finite x/y pairs from 0 to 1.")
        points.append((x, y))

    if len(set(points)) < 3 or any(
        points[index] == points[(index + 1) % len(points)]
        for index in range(len(points))
    ):
        raise ValueError("Crop polygon must have at least three distinct points.")
    signed_area = sum(
        x1 * y2 - x2 * y1
        for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
    )
    if abs(signed_area) < 1e-8:
        raise ValueError("Crop polygon must enclose a non-zero area.")
    return tuple(points)


def polygon_pixel_points(
    polygon: CropPolygon,
    frame_width: int,
    frame_height: int,
) -> tuple[tuple[int, int], ...]:
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive.")
    return tuple(
        (
            min(frame_width - 1, max(0, int(x * frame_width))),
            min(frame_height - 1, max(0, int(y * frame_height))),
        )
        for x, y in validate_crop_polygon(polygon)
    )


def polygon_pixel_bounds(
    polygon: CropPolygon,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    points = polygon_pixel_points(polygon, frame_width, frame_height)
    left = min(point[0] for point in points)
    top = min(point[1] for point in points)
    right = max(point[0] for point in points) + 1
    bottom = max(point[1] for point in points) + 1
    return left, top, right, bottom


def normalized_crop_polygon(
    points: list[tuple[int, int]],
    frame_width: int,
    frame_height: int,
) -> CropPolygon:
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame dimensions must be positive.")
    if any(
        not (0 <= x < frame_width and 0 <= y < frame_height)
        for x, y in points
    ):
        raise ValueError("Crop polygon points must be inside the frame.")
    return validate_crop_polygon(
        [(x / frame_width, y / frame_height) for x, y in points]
    )


def _rectangle_to_polygon(raw_bounds: object) -> CropPolygon:
    if (
        not isinstance(raw_bounds, (list, tuple))
        or len(raw_bounds) != 4
        or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            for value in raw_bounds
        )
    ):
        raise ValueError("Legacy crop bounds must contain four numbers.")
    bounds = tuple(float(value) for value in raw_bounds)
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in bounds):
        raise ValueError("Legacy crop bounds must be finite values from 0 to 1.")
    x1, y1, x2, y2 = bounds
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Legacy crop bounds must have positive width and height.")
    return ((x1, y1), (x2, y1), (x2, y2), (x1, y2))
