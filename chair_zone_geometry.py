Bounds = tuple[int, int, int, int]


def move_bounds(
    bounds: Bounds,
    offset_x: int,
    offset_y: int,
    frame_width: int,
    frame_height: int,
) -> Bounds:
    x1, y1, x2, y2 = bounds
    width = x2 - x1
    height = y2 - y1
    moved_x1 = min(max(0, x1 + offset_x), frame_width - width)
    moved_y1 = min(max(0, y1 + offset_y), frame_height - height)
    return moved_x1, moved_y1, moved_x1 + width, moved_y1 + height


def resize_bounds(
    bounds: Bounds,
    corner: str,
    x: int,
    y: int,
    frame_width: int,
    frame_height: int,
    minimum_size: int = 10,
) -> Bounds:
    if corner not in {"nw", "ne", "sw", "se"}:
        raise ValueError(f"Unsupported resize corner: {corner}")

    x1, y1, x2, y2 = bounds
    if corner.endswith("w"):
        x1 = max(0, min(x, x2 - minimum_size))
    else:
        x2 = min(frame_width, max(x, x1 + minimum_size))
    if corner.startswith("n"):
        y1 = max(0, min(y, y2 - minimum_size))
    else:
        y2 = min(frame_height, max(y, y1 + minimum_size))
    return x1, y1, x2, y2
