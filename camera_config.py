import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class CameraConfig:
    id: str
    name: str
    url: str = field(repr=False)
    enabled: bool = True


def load_camera_configs(
    path: Path,
    default_sources: list[str],
) -> list[CameraConfig]:
    if not path.exists():
        configs = [
            CameraConfig(
                id=f"camera-{index}",
                name=f"Camera {index}",
                url=source,
            )
            for index, source in enumerate(default_sources, start=1)
        ]
        save_camera_configs(path, configs)
        return configs

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read camera configuration from {path}.") from error

    if (
        not isinstance(payload, dict)
        or isinstance(payload.get("version"), bool)
        or payload.get("version") != 1
        or not isinstance(payload.get("cameras"), list)
    ):
        raise ValueError(f"Invalid camera configuration structure in {path}.")

    configs: list[CameraConfig] = []
    for item in payload["cameras"]:
        if not isinstance(item, dict):
            raise ValueError(f"Invalid camera entry in {path}.")
        camera_id = item.get("id")
        name = item.get("name")
        url = item.get("url")
        enabled = item.get("enabled")
        if (
            not isinstance(camera_id, str)
            or not isinstance(name, str)
            or not isinstance(url, str)
            or not isinstance(enabled, bool)
        ):
            raise ValueError(f"Invalid camera entry in {path}.")
        configs.append(CameraConfig(camera_id, name, url, enabled))

    validate_camera_configs(configs)
    return configs


def validate_camera_configs(configs: list[CameraConfig]) -> None:
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for config in configs:
        if not isinstance(config.id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,64}",
            config.id,
        ):
            raise ValueError("Camera IDs must contain only letters, numbers, '_' or '-'.")
        if config.id in seen_ids:
            raise ValueError("Camera IDs must be unique.")
        if (
            not isinstance(config.name, str)
            or not isinstance(config.url, str)
            or not isinstance(config.enabled, bool)
        ):
            raise ValueError("Camera configuration fields have invalid types.")
        name = config.name.strip()
        if (
            not name
            or len(name) > 64
            or config.name != name
            or any(ord(character) < 32 for character in name)
        ):
            raise ValueError("Camera names must be 1 to 64 printable characters.")
        normalized_name = name.casefold()
        if normalized_name in seen_names:
            raise ValueError("Camera names must be unique.")
        _validate_rtsp_url(config.url)
        seen_ids.add(config.id)
        seen_names.add(normalized_name)


def validate_camera_details(name: str, url: str) -> tuple[str, str]:
    normalized_name = name.strip()
    if (
        not normalized_name
        or len(normalized_name) > 64
        or any(ord(character) < 32 for character in normalized_name)
    ):
        raise ValueError("Camera names must be 1 to 64 printable characters.")
    normalized_url = url.strip()
    _validate_rtsp_url(normalized_url)
    return normalized_name, normalized_url


def save_camera_configs(path: Path, configs: list[CameraConfig]) -> None:
    validate_camera_configs(configs)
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
                {
                    "version": 1,
                    "cameras": [
                        {
                            "id": config.id,
                            "name": config.name,
                            "url": config.url,
                            "enabled": config.enabled,
                        }
                        for config in configs
                    ],
                },
                temporary_file,
                indent=2,
            )
            temporary_file.write("\n")
        os.chmod(temporary_path, 0o600)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _validate_rtsp_url(url: str) -> None:
    if not url or len(url) > 2048 or any(character.isspace() for character in url):
        raise ValueError("Enter a valid RTSP URL.")
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        parsed.port
    except ValueError as error:
        raise ValueError("Enter a valid RTSP URL.") from error
    if parsed.scheme.lower() != "rtsp" or not hostname:
        raise ValueError("Camera URLs must use rtsp:// and include a host.")
