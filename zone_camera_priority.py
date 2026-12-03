import json
import os
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path


def normalize_zone_label(label: str) -> str:
    normalized = label.strip().casefold()
    if not normalized:
        raise ValueError("Zone labels cannot be empty.")
    return normalized


def preferred_camera_for_zone(
    label: str,
    priorities: Mapping[str, str],
    camera_ids_by_label: Mapping[str, Collection[str]],
) -> str | None:
    normalized_label = normalize_zone_label(label)
    preferred_camera = priorities.get(normalized_label)
    if (
        preferred_camera is not None
        and preferred_camera in camera_ids_by_label.get(normalized_label, ())
    ):
        return preferred_camera
    return None


def is_zone_active_for_camera(
    label: str,
    camera_id: str,
    priorities: Mapping[str, str],
    camera_ids_by_label: Mapping[str, Collection[str]],
) -> bool:
    preferred_camera = preferred_camera_for_zone(
        label,
        priorities,
        camera_ids_by_label,
    )
    return preferred_camera is None or preferred_camera == camera_id


def load_zone_camera_priorities(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read camera priorities from {path}."
        ) from error
    if (
        not isinstance(payload, dict)
        or payload.get("version") != 1
        or isinstance(payload.get("version"), bool)
        or not isinstance(payload.get("preferred_cameras"), dict)
    ):
        raise ValueError(f"Invalid camera priorities in {path}.")

    priorities: dict[str, str] = {}
    for label, camera_id in payload["preferred_cameras"].items():
        if not isinstance(label, str) or not isinstance(camera_id, str) or not camera_id:
            raise ValueError(f"Invalid zone-to-camera priority in {path}.")
        normalized_label = normalize_zone_label(label)
        if normalized_label in priorities:
            raise ValueError(f"Duplicate zone priority label in {path}: {label}")
        priorities[normalized_label] = camera_id
    return priorities


def save_zone_camera_priorities(path: Path, priorities: dict[str, str]) -> None:
    normalized: dict[str, str] = {}
    for label, camera_id in priorities.items():
        if not isinstance(label, str) or not isinstance(camera_id, str) or not camera_id:
            raise ValueError("Camera priorities require a label and camera ID.")
        normalized_label = normalize_zone_label(label)
        if normalized_label in normalized:
            raise ValueError(f"Duplicate zone priority label: {label}")
        normalized[normalized_label] = camera_id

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
            json.dump(
                {"version": 1, "preferred_cameras": normalized},
                temporary_file,
                indent=2,
            )
            temporary_file.write("\n")
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
