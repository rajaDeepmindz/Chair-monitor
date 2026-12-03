import math
import textwrap
from collections.abc import Sequence

from PIL import Image, ImageDraw

ZoneImageEntry = tuple[str, str, Image.Image | None, str | None]


def build_zone_collage(
    entries: Sequence[ZoneImageEntry],
    *,
    columns: int = 3,
    cell_width: int = 400,
    cell_height: int = 260,
) -> Image.Image:
    if columns < 1 or cell_width < 100 or cell_height < 100:
        raise ValueError("Zone collage dimensions must be positive and usable.")
    tile_count = max(1, len(entries))
    columns = min(columns, tile_count)
    rows = math.ceil(tile_count / columns)
    collage = Image.new(
        "RGB",
        (columns * cell_width, rows * cell_height),
        (11, 18, 32),
    )
    draw = ImageDraw.Draw(collage)

    tiles = list(entries) or [("No cameras", "No zones configured", None, None)]
    for index, (camera_name, zone_name, image, status) in enumerate(tiles):
        column = index % columns
        row = index // columns
        left = column * cell_width
        top = row * cell_height
        draw.rounded_rectangle(
            (left + 6, top + 6, left + cell_width - 7, top + cell_height - 7),
            radius=8,
            fill=(22, 34, 56),
            outline=(38, 56, 84),
            width=2,
        )
        title = textwrap.shorten(
            f"{camera_name} / {zone_name}",
            width=max(16, cell_width // 8),
            placeholder="...",
        )
        draw.text((left + 16, top + 13), title, fill=(241, 245, 249))
        if status:
            draw.text(
                (left + 16, top + 32),
                textwrap.shorten(status, width=max(16, cell_width // 8)),
                fill=(245, 158, 11),
            )

        image_left = left + 14
        image_top = top + 54
        image_width = cell_width - 28
        image_height = cell_height - 68
        if image is None:
            draw.text(
                (image_left + 8, image_top + 8),
                "Waiting for camera frame",
                fill=(148, 163, 184),
            )
            continue
        thumbnail = image.convert("RGB")
        thumbnail.thumbnail(
            (image_width, image_height),
            Image.Resampling.LANCZOS,
        )
        paste_x = image_left + (image_width - thumbnail.width) // 2
        paste_y = image_top + (image_height - thumbnail.height) // 2
        collage.paste(thumbnail, (paste_x, paste_y))

    return collage
