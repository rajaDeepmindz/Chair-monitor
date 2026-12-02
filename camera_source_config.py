import os
from pathlib import Path
from typing import Mapping


def load_camera_sources(
    env_path: Path,
    environment: Mapping[str, str] | None = None,
) -> list[str]:
    environment = os.environ if environment is None else environment
    environment_sources = _numbered_sources(environment)
    environment_default = (
        environment.get("CCTV_RTSP_URL", "").strip().strip("\"'")
    )
    if environment_default or environment_sources:
        sources = [environment_default] if environment_default else []
        sources.extend(environment_sources)
    else:
        default_sources: list[str] = []
        numbered_sources: dict[int, str] = {}
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                key, separator, value = line.partition("=")
                if not separator:
                    continue
                key = key.strip()
                value = value.strip().strip("\"'")
                if key == "CCTV_RTSP_URL":
                    if value:
                        default_sources.append(value)
                elif key.startswith("CCTV_RTSP_URL_") and key[14:].isdigit():
                    if value:
                        numbered_sources[int(key[14:])] = value
        sources = default_sources + [
            numbered_sources[index] for index in sorted(numbered_sources)
        ]

    if not sources:
        return []
    if any(not source.lower().startswith("rtsp://") for source in sources):
        raise ValueError("Every configured CCTV source must be an RTSP URL.")
    return sources


def _numbered_sources(environment: Mapping[str, str]) -> list[str]:
    numbered: dict[int, str] = {}
    for key, value in environment.items():
        if key.startswith("CCTV_RTSP_URL_") and key[14:].isdigit() and value.strip():
            numbered[int(key[14:])] = value.strip().strip("\"'")
    return [numbered[index] for index in sorted(numbered)]
