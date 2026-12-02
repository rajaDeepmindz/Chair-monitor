import json
import math
from pathlib import Path
from typing import TypedDict


class DeskZone(TypedDict):
    name: str
    bounds: tuple[float, float, float, float]


def load_desk_zones(path: Path) -> list[DeskZone]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Could not read chair zones from {path}: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("zones"), list):
        raise ValueError(f"Chair-zone file must contain a 'zones' list: {path}")

    zones: list[DeskZone] = []
    seen_names: set[str] = set()
    for zone in payload["zones"]:
        if not isinstance(zone, dict):
            raise ValueError(f"Invalid chair zone in {path}: each zone must be an object.")
        name = zone.get("name")
        bounds = zone.get("bounds")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Invalid chair zone name in {path}.")
        normalized_name = name.strip().casefold()
        if normalized_name in seen_names:
            raise ValueError(f"Chair-zone names must be unique in {path}: {name}")
        if (
            not isinstance(bounds, list)
            or len(bounds) != 4
            or any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
                for value in bounds
            )
        ):
            raise ValueError(
                f"Invalid normalized bounds for chair zone '{name}' in {path}."
            )
        x1, y1, x2, y2 = bounds
        if x1 >= x2 or y1 >= y2:
            raise ValueError(
                f"Chair zone '{name}' has an empty or reversed area in {path}."
            )
        zones.append(
            {
                "name": name.strip(),
                "bounds": tuple(float(value) for value in bounds),
            }
        )
        seen_names.add(normalized_name)
    return zones


def save_desk_zones(path: Path, zones: list[DeskZone]) -> None:
    path.write_text(
        json.dumps({"zones": zones}, indent=2) + "\n",
        encoding="utf-8",
    )


def zone_pixel_bounds(
    zone: DeskZone,
    frame_width: int,
    frame_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = zone["bounds"]
    return (
        int(x1 * frame_width),
        int(y1 * frame_height),
        int(x2 * frame_width),
        int(y2 * frame_height),
    )
