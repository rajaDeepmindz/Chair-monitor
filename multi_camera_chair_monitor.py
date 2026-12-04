import math
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from PIL import Image, ImageTk
import torch
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES
from rfdetr.detr import RFDETRInference
from ultralytics import YOLO

from camera_crop_config import (
    CropPolygon,
    load_camera_crops,
    polygon_pixel_bounds,
    polygon_pixel_points,
    save_camera_crops,
    validate_crop_polygon,
)
from camera_config import (
    CameraConfig,
    save_camera_configs,
    validate_camera_details,
)
from chair_zone_config import DeskZone, load_desk_zones, save_desk_zones, zone_pixel_bounds
from chair_zone_geometry import move_bounds, resize_bounds
from sitting_detection import is_sitting_pose
from seat_reporting import (
    DailySeatReport,
    REPORT_WINDOW_LABEL,
    add_sampled_interval,
    load_daily_report,
    save_daily_report,
    summarize_daily_report,
    write_daily_report_csv,
)
from zone_camera_priority import (
    is_zone_active_for_camera,
    load_zone_camera_priorities,
    normalize_zone_label,
    preferred_camera_for_zone,
    save_zone_camera_priorities,
)
from zone_collage import ZoneImageEntry, build_zone_collage

BACKGROUND = "#0B1220"
SIDEBAR = "#101B2D"
PANEL = "#162238"
PANEL_HOVER = "#1D2D46"
PRIMARY = "#2563EB"
PRIMARY_HOVER = "#3B82F6"
SUCCESS = "#22C55E"
DANGER = "#DC3545"
WARNING = "#F59E0B"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
BORDER = "#263854"
GREEN = SUCCESS
BLUE = PRIMARY
MAX_SAMPLE_GAP_SECONDS = 3.0
OCCUPANCY_RELEASE_GRACE_SECONDS = 2.0
MIN_ZONE_SIZE_PIXELS = 10
MIN_CROP_SIZE_PIXELS = 32
MIN_CROP_WIDTH_RATIO = 0.08
MIN_CROP_HEIGHT_RATIO = 0.12
RFDETR_FALLBACK_INTERVAL_SECONDS = 0.75
RFDETR_FALLBACK_CACHE_SECONDS = 1.25
RFDETR_PERSON_CONFIDENCE = 0.25
RFDETR_CROP_PADDING = 0.15

PersonBounds = tuple[float, float, float, float]
InferenceResult = tuple[
    int,
    np.ndarray,
    float,
    datetime,
    list[PersonBounds],
    str | None,
]


class RFDETRDetections(Protocol):
    class_id: np.ndarray | None
    xyxy: np.ndarray


@dataclass
class SeatState:
    occupied: bool = False
    seconds: float = 0.0
    last_seen: float | None = None
    pending_frames: int = 0


@dataclass(frozen=True)
class InferenceProfile:
    imgsz: int
    max_sample_gap_seconds: float
    rfdetr_fallback_interval_seconds: float
    cpu_optimized: bool


@dataclass
class CameraState:
    id: str
    name: str
    source: str = field(repr=False)
    enabled: bool
    zones_path: Path
    report_path: Path
    zones: list[DeskZone]
    report: DailySeatReport
    seats: dict[str, SeatState]
    crop_polygon: CropPolygon | None = None
    crop_revision: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    source_revision: int = 0
    removed: bool = False
    latest_frame: np.ndarray | None = None
    resolution: tuple[int, int] | None = None
    latest_capture_monotonic: float | None = None
    latest_capture_time: datetime | None = None
    sequence: int = 0
    processed_sequence: int = 0
    last_sample_monotonic: float | None = None
    last_sample_time: datetime | None = None
    last_occupied_seats: set[str] = field(default_factory=set)
    last_report_save_monotonic: float = field(default_factory=time.monotonic)
    connection_status: str = "OFF"
    processing_error: str | None = None
    canvas: tk.Canvas | None = None
    status_label: tk.Label | None = None
    summary_label: tk.Label | None = None
    users_table_frame: tk.Frame | None = None
    users_table: ttk.Treeview | None = None
    timestamp_label: tk.Label | None = None
    resolution_label: tk.Label | None = None
    fullscreen_resolution_label: tk.Label | None = None
    occupancy_bar: tk.Canvas | None = None
    feedback_label: tk.Label | None = None
    collapse_button: tk.Button | None = None
    view_users_button: tk.Button | None = None
    heatmap_button: tk.Button | None = None
    card_content: tk.Frame | None = None
    fullscreen_window: tk.Toplevel | None = None
    fullscreen_canvas: tk.Canvas | None = None
    fullscreen_heatmap_button: tk.Button | None = None
    fullscreen_photo: ImageTk.PhotoImage | None = None
    fullscreen_item: int | None = None
    enabled_var: tk.BooleanVar | None = None
    hint_background: int | None = None
    hint_text: int | None = None
    display_geometry: tuple[int, int, int, int, int, int] | None = None
    frame_item: int | None = None
    photo: ImageTk.PhotoImage | None = None
    drag_start: tuple[int, int, int, int] | None = None
    drag_mode: str | None = None
    drag_zone_name: str | None = None
    drag_initial_bounds: tuple[int, int, int, int] | None = None
    draft_item: int | None = None
    crop_gesture_start: tuple[int, int, int, int] | None = None
    crop_last_canvas_point: tuple[int, int] | None = None
    crop_mouse_down: bool = False
    crop_gesture_moved: bool = False
    crop_draft_polygon: CropPolygon | None = None
    crop_draft_points: list[tuple[float, float]] = field(default_factory=list)
    crop_draft_closed: bool = False
    inference_result: InferenceResult | None = None
    rendered_frame: np.ndarray | None = None
    raw_frame: np.ndarray | None = None
    heatmap: np.ndarray | None = None
    show_heatmap: bool = False
    latest_people: list[PersonBounds] = field(default_factory=list)
    collapsed: bool = False
    show_users_table: bool = False

    @property
    def label(self) -> str:
        return self.name


def _legacy_camera_index(camera_id: str) -> int | None:
    match = re.fullmatch(r"camera-(\d+)", camera_id)
    return int(match.group(1)) if match else None


def _camera_paths(
    project_dir: Path,
    camera_id: str,
    report_date: date,
) -> tuple[Path, Path]:
    camera_index = _legacy_camera_index(camera_id)
    if camera_index == 1:
        zones_path = project_dir / "desk_zones.json"
        report_prefix = ""
    elif camera_index is not None:
        zones_path = project_dir / f"desk_zones_camera_{camera_index}.json"
        report_prefix = f"camera_{camera_index}_"
    else:
        zones_path = project_dir / f"desk_zones_camera_{camera_id}.json"
        report_prefix = f"camera_{camera_id}_"
    report_path = (
        project_dir
        / "seat_occupancy_data"
        / f"{report_prefix}{report_date.isoformat()}.json"
    )
    return zones_path, report_path


def _person_overlaps_zone(
    bounds: PersonBounds,
    zone: DeskZone,
    frame_width: int,
    frame_height: int,
) -> bool:
    person_x1, person_y1, person_x2, person_y2 = bounds
    zone_x1, zone_y1, zone_x2, zone_y2 = zone_pixel_bounds(
        zone,
        frame_width,
        frame_height,
    )
    center_x = (person_x1 + person_x2) / 2
    center_y = (person_y1 + person_y2) / 2
    if zone_x1 <= center_x <= zone_x2 and zone_y1 <= center_y <= zone_y2:
        return True

    person_area = max(1.0, (person_x2 - person_x1) * (person_y2 - person_y1))
    overlap_width = max(0.0, min(person_x2, zone_x2) - max(person_x1, zone_x1))
    overlap_height = max(0.0, min(person_y2, zone_y2) - max(person_y1, zone_y1))
    return overlap_width * overlap_height / person_area >= 0.2


def _boxes_match(first: PersonBounds, second: PersonBounds) -> bool:
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    smaller_area = min(first_area, second_area)
    if smaller_area <= 0:
        return False
    overlap_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    overlap_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return overlap_width * overlap_height / smaller_area >= 0.5


def _offset_pose_keypoints(
    keypoints: list[list[float]],
    offset_x: int,
    offset_y: int,
) -> list[list[float]]:
    return [
        [point[0] + offset_x, point[1] + offset_y, *point[2:]]
        for point in keypoints
    ]


def _polygon_inference_crop(
    frame: np.ndarray,
    polygon: CropPolygon | None,
) -> tuple[np.ndarray, int, int]:
    frame_height, frame_width = frame.shape[:2]
    if polygon is None:
        return frame, 0, 0
    points = polygon_pixel_points(polygon, frame_width, frame_height)
    left, top, right, bottom = polygon_pixel_bounds(
        polygon,
        frame_width,
        frame_height,
    )
    cropped = frame[top:bottom, left:right].copy()
    local_points = np.asarray(
        [(x - left, y - top) for x, y in points],
        dtype=np.int32,
    )
    mask = np.zeros(cropped.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [local_points], 255)
    cropped[mask == 0] = 0
    return cropped, left, top


def _bounds_center_in_polygon(
    bounds: PersonBounds,
    polygon: CropPolygon,
    frame_width: int,
    frame_height: int,
) -> bool:
    center = (
        (bounds[0] + bounds[2]) / 2,
        (bounds[1] + bounds[3]) / 2,
    )
    polygon_points = np.asarray(
        polygon_pixel_points(polygon, frame_width, frame_height),
        dtype=np.int32,
    )
    return cv2.pointPolygonTest(polygon_points, center, False) >= 0


def _rfdetr_person_candidates(
    detections: RFDETRDetections,
    person_class_id: int,
    zones: list[DeskZone],
    pose_bounds: list[PersonBounds],
    frame_width: int,
    frame_height: int,
    offset_x: int = 0,
    offset_y: int = 0,
    crop_polygon: CropPolygon | None = None,
) -> list[PersonBounds]:
    if detections.class_id is None:
        return []
    candidates: list[PersonBounds] = []
    for class_id, raw_bounds in zip(detections.class_id, detections.xyxy):
        if int(class_id) != person_class_id or len(raw_bounds) < 4:
            continue
        bounds: PersonBounds = (
            float(raw_bounds[0]) + offset_x,
            float(raw_bounds[1]) + offset_y,
            float(raw_bounds[2]) + offset_x,
            float(raw_bounds[3]) + offset_y,
        )
        if (
            not all(math.isfinite(value) for value in bounds)
            or bounds[2] <= bounds[0]
            or bounds[3] <= bounds[1]
            or (
                crop_polygon is not None
                and not _bounds_center_in_polygon(
                    bounds,
                    crop_polygon,
                    frame_width,
                    frame_height,
                )
            )
            or not any(
                _person_overlaps_zone(bounds, zone, frame_width, frame_height)
                for zone in zones
            )
            or any(_boxes_match(bounds, pose_box) for pose_box in pose_bounds)
        ):
            continue
        candidates.append(bounds)
    return candidates


def _padded_crop_bounds(
    bounds: PersonBounds,
    frame_width: int,
    frame_height: int,
    padding: float = RFDETR_CROP_PADDING,
) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = bounds
    if not all(math.isfinite(value) for value in bounds) or x2 <= x1 or y2 <= y1:
        return None
    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding
    left = max(0, math.floor(x1 - pad_x))
    top = max(0, math.floor(y1 - pad_y))
    right = min(frame_width, math.ceil(x2 + pad_x))
    bottom = min(frame_height, math.ceil(y2 + pad_y))
    return (left, top, right, bottom) if right > left and bottom > top else None


def _inference_profile(
    cuda_available: bool,
    enabled_camera_count: int,
) -> InferenceProfile:
    if cuda_available:
        return InferenceProfile(
            imgsz=960,
            max_sample_gap_seconds=MAX_SAMPLE_GAP_SECONDS,
            rfdetr_fallback_interval_seconds=RFDETR_FALLBACK_INTERVAL_SECONDS,
            cpu_optimized=False,
        )
    camera_count = max(1, enabled_camera_count)
    return InferenceProfile(
        imgsz=640,
        max_sample_gap_seconds=max(15.0, 15.0 + 5.0 * camera_count),
        rfdetr_fallback_interval_seconds=max(30.0, 10.0 * camera_count),
        cpu_optimized=True,
    )


def accumulate_seated_heatmap(
    heatmap: np.ndarray,
    people: list[PersonBounds],
) -> None:
    height, width = heatmap.shape
    if height == 0 or width == 0:
        return
    for x1, y1, x2, y2 in people:
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            continue
        box_width = x2 - x1
        box_height = y2 - y1
        if box_width <= 0 or box_height <= 0:
            continue
        center = (
            min(max(round((x1 + x2) / 2), 0), width - 1),
            min(max(round((y1 + y2) / 2), 0), height - 1),
        )
        radius = max(3, round(min(box_width, box_height) * 0.25))
        cv2.circle(heatmap, center, radius, 1.0, thickness=-1)


def apply_seated_heatmap(frame: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    if heatmap.shape != frame.shape[:2] or not np.any(heatmap):
        return frame.copy()
    normalized = cv2.normalize(
        heatmap,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
    ).astype(np.uint8)
    intensity = normalized.astype(np.float32) / 255.0
    red = np.where(intensity <= 0.5, 255.0, 510.0 * (1.0 - intensity))
    green = np.where(intensity <= 0.5, 510.0 * intensity, 255.0)
    colors = np.stack(
        (np.zeros_like(intensity), green, red),
        axis=-1,
    )
    alpha = (normalized.astype(np.float32) / 255.0 * 0.6)[..., None]
    blended = frame.astype(np.float32) * (1.0 - alpha) + colors * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def run_multi_camera_chair_monitor(
    configs: list[CameraConfig],
    project_dir: Path,
    config_path: Path,
) -> None:
    camera_crops = load_camera_crops(project_dir / "camera_crop_areas.json")
    person_class_id = next(
        (
            class_id
            for class_id, name in COCO_CLASSES.items()
            if name.strip().lower() == "person"
        ),
        None,
    )
    if person_class_id is None:
        raise RuntimeError("RF-DETR's COCO classes do not include person.")
    inference_profile = _inference_profile(
        torch.cuda.is_available(),
        sum(config.enabled for config in configs),
    )
    report_date = date.today()
    cameras: list[CameraState] = []
    for config in configs:
        zones_path, report_path = _camera_paths(
            project_dir,
            config.id,
            report_date,
        )
        zones = load_desk_zones(zones_path)
        report = load_daily_report(
            report_path,
            report_date,
            [zone["name"] for zone in zones],
        )
        cameras.append(
            CameraState(
                id=config.id,
                name=config.name,
                source=config.url,
                enabled=config.enabled,
                zones_path=zones_path,
                report_path=report_path,
                zones=zones,
                report=report,
                seats={zone["name"]: SeatState() for zone in zones},
                crop_polygon=camera_crops.get(config.id),
                connection_status="Connecting..." if config.enabled else "OFF",
            )
        )

    monitor = MultiCameraChairMonitor(
        cameras,
        int(person_class_id),
        config_path,
        project_dir,
        inference_profile,
    )
    monitor.run()


class MultiCameraChairMonitor:
    def __init__(
        self,
        cameras: list[CameraState],
        person_class_id: int,
        config_path: Path,
        project_dir: Path,
        inference_profile: InferenceProfile,
    ) -> None:
        self.cameras = cameras
        self.model: YOLO | None = None
        self.person_detector: RFDETRInference | None = None
        self.person_class_id = person_class_id
        self.config_path = config_path
        self.project_dir = project_dir
        self.crop_config_path = project_dir / "camera_crop_areas.json"
        self.zone_configuration_lock = threading.RLock()
        self.zone_priority_path = project_dir / "camera_zone_priorities.json"
        self.zone_camera_priorities = load_zone_camera_priorities(
            self.zone_priority_path
        )
        self.zone_camera_ids_by_label = self._build_zone_camera_index()
        self.zone_configuration_revision = 0
        self.inference_profile = inference_profile
        self.last_cpu_fallback_attempt = (
            time.monotonic() - inference_profile.rfdetr_fallback_interval_seconds
        )
        self.running = True
        self.setup_mode = False
        self.crop_editor_camera_id: str | None = None
        self.crop_return_view: tuple[str, str] | None = None
        self.view_mode = "grid"
        self.grid_column_count = 2
        self._layout_resize_pending = False
        self.header_compact_layout: bool | None = None
        self.zone_collage_window: tk.Toplevel | None = None
        self.zone_collage_canvas: tk.Canvas | None = None
        self.zone_collage_photo: ImageTk.PhotoImage | None = None
        self.zone_collage_image_item: int | None = None
        self.zone_collage_after_id: str | None = None
        self.focus_camera_id = next(
            (camera.id for camera in cameras if camera.enabled),
            cameras[0].id if cameras else "",
        )

        self.root = tk.Tk()
        self.root.title("Chair occupancy monitor")
        self.root.configure(bg=BACKGROUND)
        self.root.attributes("-fullscreen", True)
        self.root.minsize(1000, 680)
        self._build_ui()
        self.root.title("Chair occupancy monitor - loading models")
        self.root.protocol("WM_DELETE_WINDOW", self.stop)

        for camera in self.cameras:
            self._start_capture_thread(camera)
        self.live_status_label.configure(
            text="● LOADING MODELS",
            fg=WARNING,
        )
        threading.Thread(
            target=self._initialize_models,
            name="chair-model-initialization",
            daemon=True,
        ).start()
        self.root.after(0, self.update_frames)

    def _initialize_models(self) -> None:
        try:
            model_path = self.project_dir / "yolo11s-pose.pt"
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Required model file was not found: {model_path.name}"
                )
            model = YOLO(str(model_path))
            person_detector = RFDETRNano(
                resolution=640,
                device="cuda" if torch.cuda.is_available() else "cpu",
            ).inference(compile=False, batch_size=1)
        except Exception as error:
            self.root.after(0, lambda reason=str(error): self._model_load_failed(reason))
            return

        if not self.running:
            return
        self.model = model
        self.person_detector = person_detector
        self.root.after(
            0,
            self._models_loaded,
        )
        threading.Thread(
            target=self._inference_loop,
            name="chair-pose-inference",
            daemon=True,
        ).start()

    def _model_load_failed(self, reason: str) -> None:
        if not self.running:
            return
        self.root.title("Chair occupancy monitor - model initialization failed")
        self.live_status_label.configure(
            text="● MODEL ERROR",
            fg=DANGER,
        )
        messagebox.showerror(
            "Chair Monitor could not start detection",
            f"The monitor window is open, but AI models could not be initialized.\n\n{reason}",
            parent=self.root,
        )

    def _models_loaded(self) -> None:
        if not self.running:
            return
        self.root.title("Chair occupancy monitor")
        self.live_status_label.configure(
            text="● LIVE",
            fg=SUCCESS,
        )

    def _build_zone_camera_index(self) -> dict[str, set[str]]:
        camera_ids_by_label: dict[str, set[str]] = {}
        for camera in self.cameras:
            with camera.lock:
                zones = list(camera.zones)
            for zone in zones:
                label = normalize_zone_label(zone["name"])
                camera_ids_by_label.setdefault(label, set()).add(camera.id)
        return camera_ids_by_label

    def _active_zones(
        self,
        camera: CameraState,
        zones: list[DeskZone] | None = None,
        *,
        priorities: Mapping[str, str] | None = None,
        camera_ids_by_label: Mapping[str, set[str]] | None = None,
    ) -> list[DeskZone]:
        if zones is None:
            with camera.lock:
                zones = list(camera.zones)
        priorities = (
            self.zone_camera_priorities if priorities is None else priorities
        )
        camera_ids_by_label = (
            self.zone_camera_ids_by_label
            if camera_ids_by_label is None
            else camera_ids_by_label
        )
        return [
            zone
            for zone in zones
            if is_zone_active_for_camera(
                zone["name"],
                camera.id,
                priorities,
                camera_ids_by_label,
            )
        ]

    def _preferred_camera_id(self, zone_name: str) -> str | None:
        return preferred_camera_for_zone(
            zone_name,
            getattr(self, "zone_camera_priorities", {}),
            getattr(self, "zone_camera_ids_by_label", {}),
        )

    def _invalidate_zone_ownership(self) -> None:
        with self.zone_configuration_lock:
            self.zone_camera_ids_by_label = self._build_zone_camera_index()
            self.zone_configuration_revision += 1
        for camera in self.cameras:
            with camera.lock:
                camera.inference_result = None
            camera.latest_people = []
            camera.heatmap = None
            camera.last_sample_monotonic = None
            camera.last_sample_time = None
            camera.last_occupied_seats = set()
            for seat in camera.seats.values():
                seat.occupied = False
                seat.seconds = 0.0
                seat.last_seen = None
                seat.pending_frames = 0
            if camera.raw_frame is not None:
                self._show_frame(
                    camera,
                    self._compose_camera_frame(
                        camera,
                        camera.raw_frame,
                        camera.latest_people,
                    ),
                )

    def edit_zone_camera_priorities(self) -> None:
        display_labels: dict[str, str] = {}
        for camera in self.cameras:
            for zone in camera.zones:
                display_labels.setdefault(
                    normalize_zone_label(zone["name"]),
                    zone["name"],
                )
        duplicate_labels = {
            label: camera_ids
            for label, camera_ids in self.zone_camera_ids_by_label.items()
            if len(camera_ids) > 1
        }
        window = tk.Toplevel(self.root)
        window.title("Camera priority by chair label")
        window.configure(bg=BACKGROUND)
        window.geometry("620x480")
        window.minsize(480, 300)
        window.transient(self.root)

        tk.Label(
            window,
            text=(
                "Use the same chair label on cameras that show the same chair. "
                "Each repeated label can be counted from one preferred camera."
            ),
            bg=BACKGROUND,
            fg=TEXT,
            justify="left",
            wraplength=570,
            font=("Arial", 10),
        ).pack(fill="x", padx=18, pady=(16, 10))

        selections: dict[str, tuple[tk.StringVar, dict[str, str]]] = {}
        if not duplicate_labels:
            tk.Label(
                window,
                text="No repeated chair labels yet. Draw the same label on multiple cameras first.",
                bg=BACKGROUND,
                fg=MUTED,
                justify="left",
                wraplength=570,
            ).pack(fill="x", padx=18, pady=10)
        else:
            container = tk.Frame(window, bg=BACKGROUND)
            container.pack(fill="both", expand=True, padx=18, pady=6)
            canvas = tk.Canvas(
                container,
                bg=BACKGROUND,
                highlightthickness=0,
            )
            scrollbar = tk.Scrollbar(
                container,
                orient="vertical",
                command=canvas.yview,
            )
            content = tk.Frame(canvas, bg=BACKGROUND)
            content.bind(
                "<Configure>",
                lambda _: canvas.configure(
                    scrollregion=canvas.bbox("all")
                ),
            )
            content_window = canvas.create_window(
                (0, 0),
                window=content,
                anchor="nw",
            )
            canvas.bind(
                "<Configure>",
                lambda event: canvas.itemconfigure(
                    content_window,
                    width=event.width,
                ),
            )
            canvas.configure(yscrollcommand=scrollbar.set)
            canvas.pack(side="left", fill="both", expand=True)
            scrollbar.pack(side="right", fill="y")
            content.grid_columnconfigure(0, weight=1)

            tk.Label(
                content,
                text="REPEATED LABEL",
                bg=BACKGROUND,
                fg=MUTED,
                font=("Arial", 8, "bold"),
            ).grid(row=0, column=0, sticky="w", padx=4, pady=6)
            tk.Label(
                content,
                text="COUNT FROM",
                bg=BACKGROUND,
                fg=MUTED,
                font=("Arial", 8, "bold"),
            ).grid(row=0, column=1, sticky="w", padx=4, pady=6)

            cameras_by_id = {camera.id: camera for camera in self.cameras}
            for row, (label, camera_ids) in enumerate(
                sorted(duplicate_labels.items()),
                start=1,
            ):
                display_label = display_labels[label]
                camera_options = {
                    f"{cameras_by_id[camera_id].name} [{camera_id}]": camera_id
                    for camera_id in sorted(camera_ids)
                    if camera_id in cameras_by_id
                }
                options = {"All cameras": ""} | camera_options
                preferred_id = self._preferred_camera_id(label)
                selected_option = next(
                    (
                        option
                        for option, camera_id in options.items()
                        if camera_id == (preferred_id or "")
                    ),
                    "All cameras",
                )
                tk.Label(
                    content,
                    text=display_label,
                    bg=BACKGROUND,
                    fg=TEXT,
                    anchor="w",
                ).grid(row=row, column=0, sticky="ew", padx=4, pady=4)
                selected = tk.StringVar(value=selected_option)
                ttk.Combobox(
                    content,
                    textvariable=selected,
                    values=tuple(options),
                    state="readonly",
                    width=32,
                ).grid(row=row, column=1, sticky="ew", padx=4, pady=4)
                selections[display_label] = (selected, options)

        buttons = tk.Frame(window, bg=BACKGROUND)
        buttons.pack(fill="x", padx=18, pady=14)
        self._button(
            buttons,
            "CANCEL",
            window.destroy,
            color=PANEL_HOVER,
        ).pack(side="right", padx=(6, 0))

        def save_priorities() -> None:
            updated_priorities = dict(self.zone_camera_priorities)
            for display_label, (selected, options) in selections.items():
                preferred_id = options.get(selected.get(), "")
                normalized_label = normalize_zone_label(display_label)
                if preferred_id:
                    updated_priorities[normalized_label] = preferred_id
                else:
                    updated_priorities.pop(normalized_label, None)
            try:
                save_zone_camera_priorities(
                    self.zone_priority_path,
                    updated_priorities,
                )
            except (OSError, ValueError) as error:
                messagebox.showerror(
                    "Could not save camera priorities",
                    f"Could not write {self.zone_priority_path}: {error}",
                    parent=window,
                )
                return
            with self.zone_configuration_lock:
                self.zone_camera_priorities = updated_priorities
                self._invalidate_zone_ownership()
            window.destroy()

        if duplicate_labels:
            self._button(buttons, "APPLY", save_priorities).pack(side="right")
        else:
            self._button(buttons, "CLOSE", window.destroy).pack(side="right")
        window.grab_set()

    def _build_zone_collage_image(self) -> Image.Image:
        entries: list[ZoneImageEntry] = []
        cameras_by_id = {camera.id: camera for camera in self.cameras}
        for camera in tuple(self.cameras):
            with camera.lock:
                zones = list(camera.zones)
                frame = camera.raw_frame
                enabled = camera.enabled
            for zone in zones:
                preferred_id = self._preferred_camera_id(zone["name"])
                status = (
                    f"PRIMARY CAMERA: {cameras_by_id[preferred_id].name}"
                    if preferred_id is not None
                    and preferred_id != camera.id
                    else None
                )
                crop_image: Image.Image | None = None
                if frame is not None and enabled:
                    frame_height, frame_width = frame.shape[:2]
                    x1, y1, x2, y2 = zone_pixel_bounds(
                        zone,
                        frame_width,
                        frame_height,
                    )
                    left = max(0, min(frame_width, x1))
                    top = max(0, min(frame_height, y1))
                    right = max(0, min(frame_width, x2))
                    bottom = max(0, min(frame_height, y2))
                    if right > left and bottom > top:
                        crop = frame[top:bottom, left:right]
                        crop_image = Image.fromarray(
                            cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                        )
                entries.append((camera.name, zone["name"], crop_image, status))
        return build_zone_collage(entries)

    def open_zone_collage(self) -> None:
        if (
            self.zone_collage_window is not None
            and self.zone_collage_window.winfo_exists()
        ):
            self.zone_collage_window.lift()
            return
        window = tk.Toplevel(self.root)
        window.title("Chair zone collage")
        window.configure(bg=BACKGROUND)
        window.geometry("1100x720")
        window.minsize(640, 420)
        window.transient(self.root)
        self.zone_collage_window = window
        self.zone_collage_canvas = None
        self.zone_collage_image_item = None
        self.zone_collage_photo = None

        toolbar = tk.Frame(window, bg=SIDEBAR)
        toolbar.pack(fill="x")
        tk.Label(
            toolbar,
            text="LIVE CHAIR ZONES",
            bg=SIDEBAR,
            fg=TEXT,
            font=("Arial", 10, "bold"),
        ).pack(side="left", padx=14, pady=10)
        self._button(
            toolbar,
            "SAVE SNAPSHOT",
            self.save_zone_collage_snapshot,
        ).pack(side="right", padx=8, pady=6)

        body = tk.Frame(window, bg=BACKGROUND)
        body.pack(fill="both", expand=True)
        canvas = tk.Canvas(
            body,
            bg=BACKGROUND,
            highlightthickness=0,
        )
        horizontal = tk.Scrollbar(
            body,
            orient="horizontal",
            command=canvas.xview,
        )
        vertical = tk.Scrollbar(
            body,
            orient="vertical",
            command=canvas.yview,
        )
        canvas.configure(
            xscrollcommand=horizontal.set,
            yscrollcommand=vertical.set,
        )
        canvas.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        self.zone_collage_canvas = canvas

        window.protocol("WM_DELETE_WINDOW", self._close_zone_collage_window)
        self._refresh_zone_collage()

    def _close_zone_collage_window(self) -> None:
        window = self.zone_collage_window
        if self.zone_collage_after_id is not None:
            self.root.after_cancel(self.zone_collage_after_id)
            self.zone_collage_after_id = None
        self.zone_collage_window = None
        self.zone_collage_canvas = None
        self.zone_collage_photo = None
        self.zone_collage_image_item = None
        if window is not None and window.winfo_exists():
            window.destroy()

    def _refresh_zone_collage(self) -> None:
        window = self.zone_collage_window
        canvas = self.zone_collage_canvas
        if window is None or canvas is None or not window.winfo_exists():
            return
        collage = self._build_zone_collage_image()
        self.zone_collage_photo = ImageTk.PhotoImage(collage, master=window)
        if self.zone_collage_image_item is None:
            self.zone_collage_image_item = canvas.create_image(
                0,
                0,
                image=self.zone_collage_photo,
                anchor="nw",
            )
        else:
            canvas.itemconfigure(
                self.zone_collage_image_item,
                image=self.zone_collage_photo,
            )
        canvas.configure(
            scrollregion=(0, 0, collage.width, collage.height)
        )
        self.zone_collage_after_id = self.root.after(
            1000,
            self._refresh_zone_collage,
        )

    def save_zone_collage_snapshot(self) -> None:
        destination = filedialog.asksaveasfilename(
            parent=self.zone_collage_window or self.root,
            title="Save chair zone collage",
            initialfile="chair_zone_collage.png",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
        )
        if not destination:
            return
        try:
            self._build_zone_collage_image().save(destination, format="PNG")
        except OSError as error:
            messagebox.showerror(
                "Could not save zone collage",
                f"Could not write the PNG file: {error}",
                parent=self.zone_collage_window or self.root,
            )

    def _build_ui(self) -> None:
        table_style = ttk.Style(self.root)
        table_style.theme_use("clam")
        table_style.configure(
            "CameraUsers.Treeview",
            background=PANEL,
            foreground=TEXT,
            fieldbackground=PANEL,
            rowheight=25,
            borderwidth=0,
            font=("Arial", 9),
        )
        table_style.configure(
            "CameraUsers.Treeview.Heading",
            background=SIDEBAR,
            foreground=TEXT,
            relief="flat",
            font=("Arial", 8, "bold"),
        )
        table_style.map(
            "CameraUsers.Treeview",
            background=[("selected", PRIMARY)],
            foreground=[("selected", "white")],
        )
        table_style.map(
            "CameraUsers.Treeview.Heading",
            background=[("active", PANEL_HOVER)],
        )
        main = tk.Frame(self.root, bg=BACKGROUND)
        main.pack(fill="both", expand=True, padx=18, pady=16)
        main.grid_columnconfigure(0, weight=1)
        main.grid_rowconfigure(2, weight=1)

        header = tk.Frame(
            main,
            bg=SIDEBAR,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        self.header = header
        header.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        header.grid_columnconfigure(0, weight=1)
        identity = tk.Frame(header, bg=SIDEBAR)
        identity.pack(side="left", fill="y", padx=18, pady=13)
        titles = tk.Frame(identity, bg=SIDEBAR)
        titles.pack(side="left")
        tk.Label(
            titles,
            text="CHAIR OCCUPANCY",
            font=("Arial", 15, "bold"),
            bg=SIDEBAR,
            fg=TEXT,
        ).pack(anchor="w")
        tk.Label(
            titles,
            text="Live chair monitoring across your cameras",
            font=("Arial", 9),
            bg=SIDEBAR,
            fg=MUTED,
        ).pack(anchor="w", pady=(2, 0))

        controls = tk.Frame(header, bg=SIDEBAR)
        self.header_identity = identity
        self.header_controls = controls
        controls.pack(side="right", padx=14, pady=12)
        self.live_status_label = tk.Label(
            controls,
            text="● LIVE",
            font=("Arial", 9, "bold"),
            bg=SIDEBAR,
            fg=SUCCESS,
        )
        self.live_status_label.pack(side="left", padx=(0, 10))
        self._button(
            controls,
            "GRID VIEW",
            lambda: self._set_view_mode("grid"),
            color=PANEL_HOVER,
        ).pack(side="left", padx=3)
        self._button(
            controls,
            "SINGLE VIEW",
            lambda: self._set_view_mode("focus"),
            color=PANEL_HOVER,
        ).pack(side="left", padx=3)
        self.focus_var = tk.StringVar(value="")
        self.focus_menu = tk.OptionMenu(controls, self.focus_var, "")
        self.focus_menu.configure(
            bg=PANEL,
            fg=TEXT,
            activebackground=PANEL_HOVER,
            activeforeground=TEXT,
            relief="flat",
            highlightthickness=0,
            font=("Arial", 9),
            padx=7,
            pady=4,
        )
        self.focus_menu["menu"].configure(
            bg=PANEL,
            fg=TEXT,
            activebackground=PRIMARY,
            activeforeground=TEXT,
        )
        self.focus_menu.pack(side="left", padx=3)
        self.setup_button = self._button(
            controls,
            "SET CHAIR AREAS",
            self.toggle_setup,
        )
        self.setup_button.pack(side="left", padx=3)
        self._button(
            controls,
            "CAMERA PRIORITY",
            self.edit_zone_camera_priorities,
            color=PANEL_HOVER,
        ).pack(side="left", padx=3)
        self._button(
            controls,
            "ZONE COLLAGE",
            self.open_zone_collage,
            color=PANEL_HOVER,
        ).pack(side="left", padx=3)
        self._button(controls, "ADD CAMERA", self.add_camera).pack(
            side="left",
            padx=3,
        )
        self._button(
            controls,
            "STOP",
            self.stop,
            color=DANGER,
        ).pack(side="left", padx=(3, 0))
        header.bind("<Configure>", self._resize_header)

        self.overview = tk.Frame(main, bg=BACKGROUND)
        self.overview.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        self.overview_values: dict[str, tk.Label] = {}
        self._build_overview_card("CAMERAS", "0 / 0 live")
        self._build_overview_card("TOTAL CHAIRS", "0 configured")
        self._build_overview_card("OCCUPIED", "0 active")
        self._build_overview_card("AVAILABLE", "0 open")
        self._build_overview_card("OCCUPANCY", "0.0%")

        body = tk.Frame(main, bg=BACKGROUND)
        body.grid(row=2, column=0, sticky="nsew")
        body.grid_rowconfigure(0, weight=1)
        body.grid_columnconfigure(0, weight=1)
        self.camera_canvas = tk.Canvas(
            body,
            bg=BACKGROUND,
            highlightthickness=0,
        )
        scrollbar = tk.Scrollbar(
            body,
            orient="vertical",
            command=self.camera_canvas.yview,
        )
        self.camera_canvas.configure(yscrollcommand=scrollbar.set)
        self.camera_canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.camera_grid = tk.Frame(self.camera_canvas, bg=BACKGROUND)
        self.camera_grid_window = self.camera_canvas.create_window(
            (0, 0),
            window=self.camera_grid,
            anchor="nw",
        )
        self.camera_grid.bind(
            "<Configure>",
            lambda _event: self.camera_canvas.configure(
                scrollregion=self.camera_canvas.bbox("all")
            ),
        )
        self.camera_canvas.bind(
            "<Configure>",
            self._resize_camera_grid,
        )
        self.root.bind("<MouseWheel>", self._scroll_camera_grid)
        self.root.bind("<Button-4>", self._scroll_camera_grid)
        self.root.bind("<Button-5>", self._scroll_camera_grid)
        self._render_camera_tiles()

    def _resize_header(self, event: tk.Event) -> None:
        compact = event.width < 1180
        if compact == self.header_compact_layout:
            return
        self.header_compact_layout = compact
        self.header_identity.pack_forget()
        self.header_controls.pack_forget()
        if compact:
            self.header_identity.pack(
                side="top",
                anchor="w",
                fill="x",
                padx=18,
                pady=(11, 4),
            )
            self.header_controls.pack(
                side="top",
                anchor="w",
                fill="x",
                padx=14,
                pady=(0, 12),
            )
        else:
            self.header_identity.pack(side="left", fill="y", padx=18, pady=13)
            self.header_controls.pack(side="right", padx=14, pady=12)

    def _build_overview_card(self, title: str, initial_value: str) -> None:
        index = len(self.overview_values)
        card = tk.Frame(
            self.overview,
            bg=PANEL,
            highlightthickness=1,
            highlightbackground=BORDER,
            padx=13,
            pady=9,
        )
        card.grid(
            row=0,
            column=index,
            sticky="ew",
            padx=(0 if index == 0 else 8, 0),
        )
        self.overview.grid_columnconfigure(index, weight=1, uniform="overview")
        tk.Label(
            card,
            text=title,
            font=("Arial", 8, "bold"),
            bg=PANEL,
            fg=MUTED,
        ).pack(anchor="w")
        value = tk.Label(
            card,
            text=initial_value,
            font=("Arial", 16, "bold"),
            bg=PANEL,
            fg=TEXT,
        )
        value.pack(anchor="w", pady=(4, 0))
        self.overview_values[title] = value

    def _resize_camera_grid(self, event: tk.Event) -> None:
        self.camera_canvas.itemconfigure(
            self.camera_grid_window,
            width=event.width,
            height=event.height if self.view_mode == "focus" else 0,
        )
        if self.view_mode == "grid":
            column_count = self._columns_for_width(event.width)
            if (
                column_count != self.grid_column_count
                and not self._layout_resize_pending
            ):
                self.grid_column_count = column_count
                self._layout_resize_pending = True
                self.root.after_idle(self._render_resized_camera_tiles)

    @staticmethod
    def _columns_for_width(width: int) -> int:
        if width >= 1850:
            return 4
        if width >= 1350:
            return 3
        if width >= 760:
            return 2
        return 1

    def _render_resized_camera_tiles(self) -> None:
        self._layout_resize_pending = False
        if self.running and self.view_mode == "grid":
            self._render_camera_tiles()

    @staticmethod
    def _button(
        parent: tk.Misc,
        text: str,
        command: Callable[[], None],
        color: str = PRIMARY,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            font=("Arial", 9, "bold"),
            bg=color,
            fg="white",
            activebackground=PRIMARY_HOVER,
            activeforeground="white",
            relief="flat",
            padx=12,
            pady=8,
            cursor="hand2",
        )

    def _scroll_camera_grid(self, event: tk.Event) -> str:
        if self.view_mode != "grid":
            return "break"
        if getattr(event, "num", None) == 4:
            amount = -3
        elif getattr(event, "num", None) == 5:
            amount = 3
        else:
            amount = -int(event.delta / 120)
        if amount:
            self.camera_canvas.yview_scroll(amount, "units")
        return "break"

    def _set_view_mode(self, mode: str) -> None:
        if self.crop_editor_camera_id is not None and mode != "focus":
            camera = self._camera_by_id(self.crop_editor_camera_id)
            if camera is not None:
                self._set_status(camera, "Save or cancel the crop edit before changing views.")
            return
        self.view_mode = mode
        self._render_camera_tiles()

    def _select_focus_camera(self, camera_id: str) -> None:
        if (
            self.crop_editor_camera_id is not None
            and camera_id != self.crop_editor_camera_id
        ):
            camera = self._camera_by_id(self.crop_editor_camera_id)
            if camera is not None:
                self._set_status(camera, "Save or cancel the crop edit before changing cameras.")
            return
        self.focus_camera_id = camera_id
        camera = self._camera_by_id(camera_id)
        self.focus_var.set(camera.name if camera is not None else "")
        if self.view_mode == "focus" or self.setup_mode:
            self._render_camera_tiles()

    def _refresh_focus_menu(self) -> None:
        menu = self.focus_menu["menu"]
        menu.delete(0, "end")
        for camera in self.cameras:
            menu.add_command(
                label=camera.name,
                command=lambda selected=camera: self._select_focus_camera(
                    selected.id
                ),
            )
        selected = self._camera_by_id(self.focus_camera_id)
        self.focus_var.set(selected.name if selected is not None else "")

    def _render_camera_tiles(self) -> None:
        for camera in self.cameras:
            self._reset_drag(camera)
            self._reset_crop_drag(camera)
            camera.canvas = None
            camera.status_label = None
            camera.summary_label = None
            camera.users_table_frame = None
            camera.users_table = None
            camera.timestamp_label = None
            camera.resolution_label = None
            camera.occupancy_bar = None
            camera.feedback_label = None
            camera.collapse_button = None
            camera.view_users_button = None
            camera.card_content = None
            camera.enabled_var = None
            camera.hint_background = None
            camera.hint_text = None
            camera.display_geometry = None
            camera.frame_item = None
            camera.photo = None
        for child in self.camera_grid.winfo_children():
            child.destroy()
        self._refresh_focus_menu()
        if self.view_mode == "focus":
            visible_cameras = [
                camera
                for camera in self.cameras
                if camera.id == self.focus_camera_id
            ]
            column_count = 1
        else:
            visible_cameras = self.cameras
            column_count = min(
                self.grid_column_count,
                max(1, len(visible_cameras)),
            )
        for column in range(max(4, column_count)):
            if column < column_count:
                self.camera_grid.grid_columnconfigure(
                    column,
                    weight=1,
                    uniform="camera",
                )
            else:
                self.camera_grid.grid_columnconfigure(
                    column,
                    weight=0,
                    uniform="",
                )
        self.camera_grid.grid_rowconfigure(
            0,
            weight=1 if self.view_mode == "focus" else 0,
        )
        for offset, camera in enumerate(visible_cameras):
            row, column = divmod(offset, column_count)
            self.camera_grid.grid_rowconfigure(
                row,
                weight=1 if self.view_mode == "focus" else 0,
            )
            self._build_camera_tile(camera, row, column, column_count)
        if not visible_cameras:
            tk.Label(
                self.camera_grid,
                text="No cameras configured. Use ADD CAMERA to add one.",
                font=("Arial", 12),
                bg=BACKGROUND,
                fg=TEXT,
                padx=20,
                pady=20,
            ).grid(row=0, column=0, sticky="nsew")
        self.camera_canvas.yview_moveto(0)
        if self.view_mode == "focus":
            self.camera_canvas.update_idletasks()
            self.camera_canvas.itemconfigure(
                self.camera_grid_window,
                height=max(1, self.camera_canvas.winfo_height()),
            )

    def _build_camera_tile(
        self,
        camera: CameraState,
        row: int,
        column: int,
        column_count: int,
    ) -> None:
        panel = tk.Frame(
            self.camera_grid,
            bg=PANEL,
            highlightthickness=1,
            highlightbackground=BORDER,
            padx=12,
            pady=11,
        )
        panel.grid(
            row=row,
            column=column,
            sticky="nsew",
            padx=6,
            pady=6,
        )
        panel.grid_rowconfigure(1, weight=1)
        panel.grid_columnconfigure(0, weight=1)
        if column_count == 1:
            panel.grid_configure(padx=4)

        header = tk.Frame(panel, bg=PANEL)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        header.grid_columnconfigure(0, weight=1)
        camera.collapse_button = self._button(
            header,
            f"{'+' if camera.collapsed else '-'}  {camera.name}",
            lambda selected=camera: self._toggle_camera_card(selected),
            color=PANEL,
        )
        camera.collapse_button.configure(
            fg=TEXT,
            activeforeground=TEXT,
            anchor="w",
            padx=5,
        )
        camera.collapse_button.pack(side="left")
        camera.resolution_label = tk.Label(
            header,
            text="RES --",
            font=("Arial", 8, "bold"),
            bg=PANEL,
            fg=MUTED,
            anchor="w",
        )
        camera.resolution_label.pack(side="left", padx=(4, 8))
        camera.enabled_var = tk.BooleanVar(value=camera.enabled)
        tk.Checkbutton(
            header,
            text="Enabled",
            variable=camera.enabled_var,
            command=lambda selected=camera: self.set_camera_enabled(
                selected,
                selected.enabled_var.get(),
            ),
            font=("Arial", 11, "bold"),
            bg=PANEL,
            fg=TEXT,
            activebackground=PANEL,
            activeforeground=TEXT,
            selectcolor=PANEL_HOVER,
            cursor="hand2",
        ).pack(side="left")
        camera.status_label = tk.Label(
            header,
            text=camera.connection_status,
            font=("Arial", 8, "bold"),
            bg=PANEL,
            fg=SUCCESS if camera.enabled else MUTED,
            anchor="e",
        )
        camera.status_label.pack(side="right", padx=(8, 10))
        self._button(
            header,
            "EDIT",
            lambda selected=camera: self.edit_camera(selected),
            color=PANEL_HOVER,
        ).pack(side="right", padx=(0, 5))
        self._button(
            header,
            "DELETE",
            lambda selected=camera: self.delete_camera(selected),
            color="#7F1D2D",
        ).pack(side="right")

        camera.card_content = tk.Frame(panel, bg=PANEL)
        camera.card_content.grid(
            row=1,
            column=0,
            sticky="nsew",
        )
        camera.card_content.grid_columnconfigure(0, weight=1)
        camera.card_content.grid_rowconfigure(0, weight=1)
        if camera.collapsed:
            camera.card_content.grid_remove()
            panel.grid_configure(sticky="ew")
        else:
            panel.grid_configure(sticky="nsew")
        camera.canvas = tk.Canvas(
            camera.card_content,
            bg="#080F1D",
            highlightthickness=0,
            cursor="crosshair",
            width=960 if self.view_mode == "focus" else 640,
            height=540 if self.view_mode == "focus" else 360,
        )
        camera.canvas.grid(row=0, column=0, sticky="nsew")
        camera.hint_background = camera.canvas.create_rectangle(
            12,
            12,
            620,
            78,
            fill=SIDEBAR,
            outline=WARNING,
            state="hidden",
        )
        camera.hint_text = camera.canvas.create_text(
            20,
            18,
            anchor="nw",
            text=(
                "Click around the boundary to add connected points, or drag to trace "
                "freehand. Close at the first point or use CLOSE POLYGON.\n"
                "Include full seated bodies with a margin. Only the polygon is "
                "analyzed; preview and network stay full-frame."
                if self.crop_editor_camera_id == camera.id
                else (
                    "Best area: include the chair seat and where a seated person's "
                    "torso/hips appear.\n"
                    "Keep one tight area per chair, clear of walkways. Detection uses "
                    "person pose, not chair color."
                )
            ),
            fill=WARNING,
            font=("Arial", 8, "bold"),
            width=585,
            state="hidden",
        )
        camera.canvas.bind(
            "<ButtonPress-1>",
            lambda event, selected=camera: self.begin_zone_drag(selected, event),
        )
        camera.canvas.bind(
            "<B1-Motion>",
            lambda event, selected=camera: self.update_zone_drag(selected, event),
        )
        camera.canvas.bind(
            "<ButtonRelease-1>",
            lambda event, selected=camera: self.finish_zone_drag(selected, event),
        )
        camera.canvas.bind(
            "<Configure>",
            lambda event, selected=camera: self._resize_camera_canvas(
                selected,
                event,
            ),
        )
        if (
            camera.enabled
            and camera.id == self.focus_camera_id
            and (
                self.setup_mode
                or self.crop_editor_camera_id == camera.id
            )
        ):
            camera.canvas.itemconfigure(camera.hint_background, state="normal")
            camera.canvas.itemconfigure(camera.hint_text, state="normal")
            camera.canvas.tag_raise(camera.hint_background)
            camera.canvas.tag_raise(camera.hint_text)

        info = tk.Frame(camera.card_content, bg=PANEL)
        info.grid(row=1, column=0, sticky="ew", pady=(8, 2))
        info.grid_columnconfigure(0, weight=1)
        camera.timestamp_label = tk.Label(
            info,
            text="Waiting for video",
            font=("Arial", 8),
            bg=PANEL,
            fg=MUTED,
            anchor="w",
        )
        camera.timestamp_label.grid(row=0, column=0, sticky="w")
        tk.Label(
            info,
            text="SITTING ONLY",
            font=("Arial", 8, "bold"),
            bg=PANEL,
            fg=SUCCESS,
        ).grid(row=0, column=1, sticky="e")
        camera.summary_label = tk.Label(
            camera.card_content,
            text="",
            font=("Arial", 10, "bold"),
            bg=PANEL,
            fg=TEXT,
            wraplength=960,
            justify="left",
            anchor="w",
        )
        camera.summary_label.grid(row=2, column=0, sticky="ew", pady=(5, 0))
        camera.occupancy_bar = tk.Canvas(
            camera.card_content,
            height=8,
            bg=PANEL,
            highlightthickness=0,
            borderwidth=0,
        )
        camera.occupancy_bar.grid(row=3, column=0, sticky="ew", pady=(4, 4))
        camera.occupancy_bar.create_rectangle(
            0,
            0,
            1000,
            8,
            fill=BORDER,
            outline="",
            tags="occupancy-track",
        )
        camera.occupancy_bar.create_rectangle(
            0,
            0,
            0,
            8,
            fill=PRIMARY,
            outline="",
            tags="occupancy-fill",
        )
        camera.users_table_frame = tk.Frame(camera.card_content, bg=PANEL)
        camera.users_table_frame.grid(
            row=5,
            column=0,
            sticky="ew",
            pady=(2, 0),
        )
        camera.users_table_frame.grid_columnconfigure(0, weight=1)
        camera.users_table = ttk.Treeview(
            camera.users_table_frame,
            columns=("user", "status", "current", "today"),
            show="headings",
            height=min(max(len(camera.zones), 2), 6),
            style="CameraUsers.Treeview",
            selectmode="browse",
        )
        for column, heading, width in (
            ("user", "User / Chair", 160),
            ("status", "Status", 100),
            ("current", "Current stay", 110),
            ("today", "Today seated", 110),
        ):
            camera.users_table.heading(column, text=heading, anchor="w")
            camera.users_table.column(
                column,
                width=width,
                minwidth=80,
                anchor="w",
                stretch=column == "user",
            )
        camera.users_table.tag_configure("occupied", foreground=SUCCESS)
        camera.users_table.tag_configure("empty", foreground=MUTED)
        camera.users_table.tag_configure("ignored", foreground=WARNING)
        camera.users_table.grid(row=0, column=0, sticky="ew")
        users_scrollbar = ttk.Scrollbar(
            camera.users_table_frame,
            orient="vertical",
            command=camera.users_table.yview,
        )
        users_scrollbar.grid(row=0, column=1, sticky="ns")
        camera.users_table.configure(yscrollcommand=users_scrollbar.set)
        if not camera.show_users_table:
            camera.users_table_frame.grid_remove()
        camera.view_users_button = self._button(
            camera.card_content,
            "HIDE USERS" if camera.show_users_table else "VIEW USERS",
            lambda selected=camera: self._toggle_camera_users(selected),
            color=PANEL_HOVER,
        )
        camera.view_users_button.grid(row=4, column=0, sticky="w", pady=(5, 0))
        actions = tk.Frame(camera.card_content, bg=PANEL)
        actions.grid(row=6, column=0, sticky="ew", pady=(8, 0))
        self._button(
            actions,
            "FULL SCREEN",
            lambda selected=camera: self.open_camera_fullscreen(selected),
            color=PRIMARY,
        ).pack(side="left")
        if self.crop_editor_camera_id == camera.id:
            self._button(
                actions,
                "SAVE CROP",
                lambda selected=camera: self._save_camera_crop(selected),
                color=SUCCESS,
            ).pack(side="left", padx=(8, 0))
            self._button(
                actions,
                "CLOSE POLYGON",
                lambda selected=camera: self._close_camera_crop_polygon(selected),
                color=PRIMARY,
            ).pack(side="left", padx=(8, 0))
            self._button(
                actions,
                "UNDO POINT",
                lambda selected=camera: self._undo_camera_crop_point(selected),
                color=PANEL_HOVER,
            ).pack(side="left", padx=(8, 0))
            self._button(
                actions,
                "FULL FRAME",
                lambda selected=camera: self._use_full_frame_crop(selected),
                color=PANEL_HOVER,
            ).pack(side="left", padx=(8, 0))
            self._button(
                actions,
                "CANCEL",
                self._cancel_camera_crop,
                color=DANGER,
            ).pack(side="left", padx=(8, 0))
        else:
            self._button(
                actions,
                "✎ EDIT CROP",
                lambda selected=camera: self._start_camera_crop_edit(selected),
                color=PANEL_HOVER,
            ).pack(side="left", padx=(8, 0))
        camera.heatmap_button = self._button(
            actions,
            "HIDE HEATMAP" if camera.show_heatmap else "SHOW HEATMAP",
            lambda selected=camera: self._toggle_camera_heatmap(selected),
            color=PRIMARY if camera.show_heatmap else PANEL_HOVER,
        )
        camera.heatmap_button.pack(side="left", padx=(8, 0))
        self._button(
            actions,
            "EXPORT CAMERA CSV",
            lambda selected=camera: self.export_report(selected),
            color=PANEL_HOVER,
        ).pack(side="left", padx=(8, 0))
        camera.feedback_label = tk.Label(
            camera.card_content,
            text="",
            font=("Arial", 8),
            bg=PANEL,
            fg=WARNING,
            anchor="w",
            justify="left",
        )
        camera.feedback_label.grid(row=7, column=0, sticky="ew", pady=(3, 0))
        panel.bind(
            "<Configure>",
            lambda event, selected=camera: self._resize_camera_details(
                selected,
                event,
            ),
        )
        if camera.rendered_frame is not None:
            self._show_frame(camera, camera.rendered_frame)

    def open_camera_fullscreen(self, camera: CameraState) -> None:
        if camera.fullscreen_window is not None:
            camera.fullscreen_window.lift()
            return

        window = tk.Toplevel(self.root)
        window.title(camera.name)
        window.configure(bg=BACKGROUND)
        window.attributes("-fullscreen", True)
        window.protocol(
            "WM_DELETE_WINDOW",
            lambda selected=camera: self._close_camera_fullscreen(selected),
        )
        window.bind(
            "<Escape>",
            lambda _event, selected=camera: self._close_camera_fullscreen(selected),
        )
        toolbar = tk.Frame(window, bg=SIDEBAR, padx=16, pady=10)
        toolbar.pack(fill="x")
        tk.Label(
            toolbar,
            text=camera.name,
            font=("Arial", 12, "bold"),
            bg=SIDEBAR,
            fg=TEXT,
        ).pack(side="left")
        camera.fullscreen_resolution_label = tk.Label(
            toolbar,
            text="RES --",
            font=("Arial", 9, "bold"),
            bg=SIDEBAR,
            fg=MUTED,
        )
        camera.fullscreen_resolution_label.pack(side="left", padx=(8, 0))
        tk.Label(
            toolbar,
            text="LIVE CAMERA VIEW",
            font=("Arial", 9, "bold"),
            bg=SIDEBAR,
            fg=SUCCESS if camera.enabled else MUTED,
        ).pack(side="left", padx=12)
        self._button(
            toolbar,
            "EXIT FULL SCREEN",
            lambda selected=camera: self._close_camera_fullscreen(selected),
            color=DANGER,
        ).pack(side="right")
        camera.fullscreen_heatmap_button = self._button(
            toolbar,
            "HIDE HEATMAP" if camera.show_heatmap else "SHOW HEATMAP",
            lambda selected=camera: self._toggle_camera_heatmap(selected),
            color=PRIMARY if camera.show_heatmap else PANEL_HOVER,
        )
        camera.fullscreen_heatmap_button.pack(side="right", padx=(0, 8))
        canvas = tk.Canvas(
            window,
            bg="#080F1D",
            highlightthickness=0,
        )
        canvas.pack(fill="both", expand=True)
        camera.fullscreen_window = window
        camera.fullscreen_canvas = canvas
        canvas.create_text(
            20,
            20,
            anchor="nw",
            text="Waiting for camera feed..." if camera.enabled else "Camera is off",
            fill=MUTED,
            font=("Arial", 14),
            tags="fullscreen-status",
        )
        canvas.bind(
            "<Configure>",
            lambda _event, selected=camera: self._render_fullscreen_frame(selected),
        )
        self._render_fullscreen_frame(camera)

    def _render_fullscreen_frame(self, camera: CameraState) -> None:
        canvas = camera.fullscreen_canvas
        frame = camera.rendered_frame
        if canvas is None or frame is None:
            return
        target_width = max(1, canvas.winfo_width())
        target_height = max(1, canvas.winfo_height())
        image, shown_width, shown_height = self._prepare_display_image(
            camera,
            frame,
            target_width,
            target_height,
        )
        camera.fullscreen_photo = ImageTk.PhotoImage(image=image)
        offset_x = (target_width - shown_width) // 2
        offset_y = (target_height - shown_height) // 2
        if camera.fullscreen_item is None:
            canvas.delete("all")
            camera.fullscreen_item = canvas.create_image(
                offset_x,
                offset_y,
                image=camera.fullscreen_photo,
                anchor="nw",
            )
        else:
            canvas.coords(camera.fullscreen_item, offset_x, offset_y)
            canvas.itemconfigure(
                camera.fullscreen_item,
                image=camera.fullscreen_photo,
            )

    def _close_camera_fullscreen(self, camera: CameraState) -> None:
        window = camera.fullscreen_window
        camera.fullscreen_window = None
        camera.fullscreen_canvas = None
        camera.fullscreen_heatmap_button = None
        camera.fullscreen_resolution_label = None
        camera.fullscreen_photo = None
        camera.fullscreen_item = None
        if window is not None and window.winfo_exists():
            window.destroy()

    def _toggle_camera_card(self, camera: CameraState) -> None:
        camera.collapsed = not camera.collapsed
        if camera.card_content is None or camera.collapse_button is None:
            return
        if camera.collapsed:
            camera.card_content.grid_remove()
            camera.card_content.master.grid_configure(sticky="ew")
            self._reset_drag(camera)
        else:
            camera.card_content.grid()
            camera.card_content.master.grid_configure(sticky="nsew")
            frame = camera.rendered_frame
            if frame is not None:
                self.root.after_idle(
                    lambda selected=camera, image=frame:
                    self._show_frame(selected, image)
                )
        camera.collapse_button.configure(
            text=f"{'+' if camera.collapsed else '-'}  {camera.name}"
        )

    def _toggle_camera_users(self, camera: CameraState) -> None:
        camera.show_users_table = not camera.show_users_table
        if camera.view_users_button is not None:
            camera.view_users_button.configure(
                text="HIDE USERS" if camera.show_users_table else "VIEW USERS"
            )
        if camera.users_table_frame is not None:
            if camera.show_users_table:
                camera.users_table_frame.grid()
            else:
                camera.users_table_frame.grid_remove()
        if camera.raw_frame is not None:
            self._show_frame(
                camera,
                self._compose_camera_frame(
                    camera,
                    camera.raw_frame,
                    camera.latest_people,
                ),
            )
        self._update_summary(camera)

    def _start_camera_crop_edit(self, camera: CameraState) -> None:
        if self.crop_editor_camera_id is not None:
            if self.crop_editor_camera_id != camera.id:
                self._set_status(camera, "Finish the other camera's crop edit first.")
            return
        if not camera.enabled or camera.raw_frame is None:
            self._set_status(camera, "Wait for this camera's live video before cropping.")
            return
        if self.setup_mode:
            self.setup_mode = False
            self.setup_button.configure(text="SET CHAIR AREAS")
        self.crop_return_view = (self.view_mode, self.focus_camera_id)
        self.crop_editor_camera_id = camera.id
        camera.crop_draft_polygon = camera.crop_polygon
        camera.crop_draft_points.clear()
        camera.crop_draft_closed = camera.crop_polygon is not None
        self._reset_crop_drag(camera)
        self.view_mode = "focus"
        self.focus_camera_id = camera.id
        self._render_camera_tiles()
        self._set_status(
            camera,
            "Click polygon points or trace the boundary with the mouse.",
        )

    def _finish_camera_crop_edit(self, camera: CameraState) -> None:
        self._reset_crop_drag(camera)
        camera.crop_draft_polygon = None
        camera.crop_draft_points.clear()
        camera.crop_draft_closed = False
        self.crop_editor_camera_id = None
        previous_view = self.crop_return_view
        self.crop_return_view = None
        if previous_view is not None:
            self.view_mode, previous_focus_id = previous_view
            if self._camera_by_id(previous_focus_id) is not None:
                self.focus_camera_id = previous_focus_id
        self._render_camera_tiles()

    def _save_camera_crop(self, camera: CameraState) -> None:
        if self.crop_editor_camera_id != camera.id:
            return
        if camera.crop_draft_polygon is None:
            self._set_status(camera, "Close a polygon with at least three points first.")
            return
        if camera.raw_frame is not None:
            frame_height, frame_width = camera.raw_frame.shape[:2]
            left, top, right, bottom = polygon_pixel_bounds(
                camera.crop_draft_polygon,
                frame_width,
                frame_height,
            )
            if (
                right - left
                < max(MIN_CROP_SIZE_PIXELS, int(frame_width * MIN_CROP_WIDTH_RATIO))
                or bottom - top
                < max(MIN_CROP_SIZE_PIXELS, int(frame_height * MIN_CROP_HEIGHT_RATIO))
            ):
                self._set_status(
                    camera,
                    "Crop is too small. Include the seated person's full body.",
                )
                return
        if not self._persist_camera_crop(camera, camera.crop_draft_polygon):
            return
        self._finish_camera_crop_edit(camera)
        self._set_status(camera, "Camera crop saved. Detection now uses this area.")

    def _close_camera_crop_polygon(self, camera: CameraState) -> None:
        if self.crop_editor_camera_id != camera.id or camera.crop_mouse_down:
            return
        if len(camera.crop_draft_points) < 3:
            self._set_status(camera, "Add at least three points before closing the polygon.")
            return
        try:
            camera.crop_draft_polygon = validate_crop_polygon(
                camera.crop_draft_points
            )
        except ValueError as error:
            self._set_status(camera, str(error))
            return
        camera.crop_draft_closed = True
        self._render_crop_editor_preview(camera)
        self._set_status(camera, "Polygon closed. Save it or undo points to adjust.")

    def _undo_camera_crop_point(self, camera: CameraState) -> None:
        if self.crop_editor_camera_id != camera.id:
            return
        if camera.crop_mouse_down:
            self._reset_crop_drag(camera)
        if not camera.crop_draft_points and camera.crop_draft_polygon is not None:
            camera.crop_draft_points = list(camera.crop_draft_polygon)
        if not camera.crop_draft_points:
            self._set_status(camera, "There are no polygon points to undo.")
            return
        camera.crop_draft_points.pop()
        camera.crop_draft_polygon = None
        camera.crop_draft_closed = False
        self._render_crop_editor_preview(camera)
        self._set_status(camera, "Last polygon point removed.")

    def _render_crop_editor_preview(self, camera: CameraState) -> None:
        if camera.raw_frame is not None:
            self._show_frame(
                camera,
                self._compose_camera_frame(
                    camera,
                    camera.raw_frame,
                    camera.latest_people,
                ),
            )

    def _use_full_frame_crop(self, camera: CameraState) -> None:
        if self.crop_editor_camera_id != camera.id:
            return
        if not self._persist_camera_crop(camera, None):
            return
        self._finish_camera_crop_edit(camera)
        self._set_status(camera, "Full-frame detection restored.")

    def _cancel_camera_crop(self) -> None:
        camera = self._camera_by_id(self.crop_editor_camera_id or "")
        if camera is None:
            return
        self._finish_camera_crop_edit(camera)
        self._set_status(camera, "Crop edit cancelled; saved crop was not changed.")

    def _persist_camera_crop(
        self,
        camera: CameraState,
        polygon: CropPolygon | None,
    ) -> bool:
        try:
            crops = load_camera_crops(self.crop_config_path)
            if polygon is None:
                crops.pop(camera.id, None)
            else:
                crops[camera.id] = validate_crop_polygon(polygon)
            save_camera_crops(self.crop_config_path, crops)
        except (OSError, RuntimeError, ValueError) as error:
            messagebox.showerror(
                "Could not save camera crop",
                f"Crop settings were not changed: {error}",
                parent=self.root,
            )
            return False
        if camera.crop_polygon != polygon:
            with camera.lock:
                camera.crop_polygon = polygon
                camera.crop_revision += 1
                camera.inference_result = None
                camera.last_sample_monotonic = None
                camera.last_sample_time = None
                camera.last_occupied_seats.clear()
                for seat in camera.seats.values():
                    seat.occupied = False
                    seat.seconds = 0.0
                    seat.last_seen = None
                    seat.pending_frames = 0
        return True

    def _toggle_camera_heatmap(self, camera: CameraState) -> None:
        camera.show_heatmap = not camera.show_heatmap
        for button in (camera.heatmap_button, camera.fullscreen_heatmap_button):
            if button is not None:
                button.configure(
                    text="HIDE HEATMAP" if camera.show_heatmap else "SHOW HEATMAP",
                    bg=PRIMARY if camera.show_heatmap else PANEL_HOVER,
                )
        if camera.raw_frame is not None:
            self._show_frame(
                camera,
                self._compose_camera_frame(
                    camera,
                    camera.raw_frame,
                    camera.latest_people,
                    accumulate_heatmap=(
                        camera.show_heatmap and camera.heatmap is None
                    ),
                ),
            )

    def _compose_camera_frame(
        self,
        camera: CameraState,
        frame: np.ndarray,
        people: list[PersonBounds],
        *,
        accumulate_heatmap: bool = False,
    ) -> np.ndarray:
        composed = frame.copy()
        if camera.show_heatmap:
            if (
                camera.heatmap is None
                or camera.heatmap.shape != frame.shape[:2]
            ):
                camera.heatmap = np.zeros(frame.shape[:2], dtype=np.float32)
            if accumulate_heatmap:
                accumulate_seated_heatmap(camera.heatmap, people)
            composed = apply_seated_heatmap(composed, camera.heatmap)
        self._draw_zones(camera, composed, people)
        return composed

    def _resize_camera_details(
        self,
        camera: CameraState,
        event: tk.Event,
    ) -> None:
        wraplength = max(180, event.width - 32)
        if camera.summary_label is not None:
            camera.summary_label.configure(wraplength=wraplength)

    def _resize_camera_canvas(
        self,
        camera: CameraState,
        event: tk.Event,
    ) -> None:
        if camera.rendered_frame is not None:
            self._show_frame(camera, camera.rendered_frame)
        if camera.canvas is not None and camera.hint_background is not None:
            right = max(20, min(event.width - 12, 620))
            camera.canvas.coords(camera.hint_background, 12, 12, right, 78)
            if camera.hint_text is not None:
                camera.canvas.itemconfigure(
                    camera.hint_text,
                    width=max(1, right - 16),
                )

    def _start_capture_thread(self, camera: CameraState) -> None:
        threading.Thread(
            target=self._capture_frames,
            args=(camera,),
            name=f"capture-{camera.id}",
            daemon=True,
        ).start()

    def _set_connection_status(self, camera: CameraState, status: str) -> None:
        with camera.lock:
            camera.connection_status = status

    def _capture_frames(self, camera: CameraState) -> None:
        capture: cv2.VideoCapture | None = None
        active_revision = -1
        retry_delay = 1.0
        try:
            while self.running:
                with camera.lock:
                    removed = camera.removed
                    enabled = camera.enabled
                    source = camera.source
                    source_revision = camera.source_revision
                if removed:
                    return
                if not enabled:
                    if capture is not None:
                        capture.release()
                        capture = None
                    active_revision = -1
                    self._set_connection_status(camera, "OFF")
                    time.sleep(0.2)
                    continue
                if capture is None or source_revision != active_revision:
                    if capture is not None:
                        capture.release()
                    self._set_connection_status(camera, "Connecting...")
                    try:
                        capture = cv2.VideoCapture(
                            source,
                            cv2.CAP_FFMPEG,
                            [
                                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                                5000,
                                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                                5000,
                            ],
                        )
                        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    except cv2.error:
                        if capture is not None:
                            capture.release()
                        capture = None
                        self._set_connection_status(
                            camera,
                            f"Stream error; retrying in {retry_delay:.0f}s",
                        )
                        time.sleep(retry_delay)
                        retry_delay = min(retry_delay * 2, 10.0)
                        continue
                    if not capture.isOpened():
                        capture.release()
                        capture = None
                        self._set_connection_status(
                            camera,
                            f"Cannot connect; retrying in {retry_delay:.0f}s",
                        )
                        time.sleep(retry_delay)
                        retry_delay = min(retry_delay * 2, 10.0)
                        continue
                    active_revision = source_revision

                try:
                    success, frame = capture.read()
                except cv2.error:
                    capture.release()
                    capture = None
                    active_revision = -1
                    self._set_connection_status(
                        camera,
                        f"Stream error; retrying in {retry_delay:.0f}s",
                    )
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 10.0)
                    continue
                if not success:
                    capture.release()
                    capture = None
                    active_revision = -1
                    self._set_connection_status(
                        camera,
                        f"Stream interrupted; retrying in {retry_delay:.0f}s",
                    )
                    time.sleep(retry_delay)
                    retry_delay = min(retry_delay * 2, 10.0)
                    continue

                captured_monotonic = time.monotonic()
                captured_at = datetime.now()
                with camera.lock:
                    if (
                        camera.removed
                        or not camera.enabled
                        or source_revision != camera.source_revision
                    ):
                        continue
                    camera.latest_frame = frame
                    camera.resolution = (frame.shape[1], frame.shape[0])
                    camera.latest_capture_monotonic = captured_monotonic
                    camera.latest_capture_time = captured_at
                    camera.connection_status = "LIVE"
                    camera.sequence += 1
                retry_delay = 1.0
        finally:
            if capture is not None:
                capture.release()

    def _camera_by_id(self, camera_id: str) -> CameraState | None:
        return next((camera for camera in self.cameras if camera.id == camera_id), None)

    def _camera_state(self, config: CameraConfig) -> CameraState:
        zones_path, report_path = _camera_paths(
            self.project_dir,
            config.id,
            date.today(),
        )
        zones = load_desk_zones(zones_path)
        report = load_daily_report(
            report_path,
            date.today(),
            [zone["name"] for zone in zones],
        )
        return CameraState(
            id=config.id,
            name=config.name,
            source=config.url,
            enabled=config.enabled,
            zones_path=zones_path,
            report_path=report_path,
            zones=zones,
            report=report,
            seats={zone["name"]: SeatState() for zone in zones},
            connection_status="Connecting..." if config.enabled else "OFF",
        )

    def _current_configs(self) -> list[CameraConfig]:
        return [
            CameraConfig(camera.id, camera.name, camera.source, camera.enabled)
            for camera in self.cameras
        ]

    def add_camera(self) -> None:
        self._show_camera_editor()

    def edit_camera(self, camera: CameraState) -> None:
        self._show_camera_editor(camera)

    def _show_camera_editor(self, camera: CameraState | None = None) -> None:
        if self.crop_editor_camera_id is not None:
            editing_camera = self._camera_by_id(self.crop_editor_camera_id)
            if editing_camera is not None:
                self._set_status(
                    editing_camera,
                    "Save or cancel the crop edit before changing cameras.",
                )
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("Edit camera" if camera is not None else "Add camera")
        dialog.configure(bg=PANEL)
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.resizable(False, False)
        name_var = tk.StringVar(value=camera.name if camera is not None else "")
        url_var = tk.StringVar(value="")

        tk.Label(dialog, text="Camera name", bg=PANEL, fg=TEXT).grid(
            row=0, column=0, sticky="w", padx=12, pady=(12, 4)
        )
        name_entry = tk.Entry(dialog, textvariable=name_var, width=52)
        name_entry.grid(row=1, column=0, sticky="ew", padx=12)
        tk.Label(
            dialog,
            text=(
                "RTSP URL (hidden)"
                if camera is None
                else "RTSP URL (leave blank to keep saved stream)"
            ),
            bg=PANEL,
            fg=TEXT,
        ).grid(
            row=2, column=0, sticky="w", padx=12, pady=(10, 4)
        )
        tk.Entry(dialog, textvariable=url_var, width=52, show="*").grid(
            row=3, column=0, sticky="ew", padx=12
        )
        buttons = tk.Frame(dialog, bg=PANEL)
        buttons.grid(row=4, column=0, sticky="e", padx=12, pady=12)
        self._button(buttons, "CANCEL", dialog.destroy, color="#475569").pack(
            side="right",
            padx=(8, 0),
        )

        def save() -> None:
            try:
                candidate_url = url_var.get().strip()
                if camera is not None and not candidate_url:
                    candidate_url = camera.source
                name, url = validate_camera_details(
                    name_var.get(),
                    candidate_url,
                )
                if (
                    camera is not None
                    and camera.source != url
                    and not messagebox.askyesno(
                        "Change camera stream",
                        "This camera's chair areas and report history will remain "
                        "attached to the new stream. For a different physical "
                        "camera, add it as a new camera instead.",
                        parent=dialog,
                    )
                ):
                    return
                if (
                    camera is not None
                    and camera.source != url
                    and not self._persist_report(camera, force=True)
                ):
                    return
                camera_id = camera.id if camera is not None else uuid4().hex
                updated_config = CameraConfig(
                    camera_id,
                    name,
                    url,
                    camera.enabled if camera is not None else True,
                )
                configs = [
                    updated_config if item.id == camera_id else item
                    for item in self._current_configs()
                ]
                if camera is None:
                    new_camera = self._camera_state(updated_config)
                    configs.append(updated_config)
                save_camera_configs(self.config_path, configs)
            except (OSError, RuntimeError, ValueError) as error:
                messagebox.showerror(
                    "Could not save camera",
                    str(error),
                    parent=dialog,
                )
                return

            if camera is None:
                with self.zone_configuration_lock:
                    self.cameras.append(new_camera)
                    self._invalidate_zone_ownership()
                self._start_capture_thread(new_camera)
                if not self.focus_camera_id:
                    self.focus_camera_id = new_camera.id
            else:
                with camera.lock:
                    camera.name = name
                    if camera.source != url:
                        camera.source = url
                        camera.source_revision += 1
                        camera.latest_frame = None
                        camera.resolution = None
                        camera.latest_capture_monotonic = None
                        camera.latest_capture_time = None
                        camera.inference_result = None
                        camera.rendered_frame = None
                        camera.raw_frame = None
                        camera.latest_people = []
                        camera.heatmap = None
                        camera.last_sample_monotonic = None
                        camera.last_sample_time = None
                        camera.last_occupied_seats = set()
                        camera.processing_error = None
                        for seat in camera.seats.values():
                            seat.occupied = False
                            seat.seconds = 0.0
                            seat.last_seen = None
                            seat.pending_frames = 0
                        camera.connection_status = (
                            "Connecting..." if camera.enabled else "OFF"
                        )
                        self._clear_camera_preview(camera)
            dialog.destroy()
            self._render_camera_tiles()

        self._button(buttons, "SAVE", save).pack(side="right")
        name_entry.focus_set()

    def set_camera_enabled(self, camera: CameraState, enabled: bool) -> None:
        previous = camera.enabled
        if self.crop_editor_camera_id == camera.id:
            if camera.enabled_var is not None:
                camera.enabled_var.set(previous)
            self._set_status(camera, "Save or cancel the crop edit before changing camera state.")
            return
        if previous and not enabled and not self._persist_report(camera, force=True):
            if camera.enabled_var is not None:
                camera.enabled_var.set(previous)
            return
        configs = [
            CameraConfig(
                item.id,
                item.name,
                item.source,
                enabled if item.id == camera.id else item.enabled,
            )
            for item in self.cameras
        ]
        try:
            save_camera_configs(self.config_path, configs)
        except (OSError, ValueError) as error:
            if camera.enabled_var is not None:
                camera.enabled_var.set(previous)
            messagebox.showerror(
                "Could not update camera",
                str(error),
                parent=self.root,
            )
            return

        with camera.lock:
            camera.enabled = enabled
            camera.connection_status = "Connecting..." if enabled else "OFF"
            if not enabled:
                camera.latest_frame = None
                camera.latest_capture_monotonic = None
                camera.latest_capture_time = None
                camera.inference_result = None
                camera.last_sample_monotonic = None
                camera.last_sample_time = None
                camera.last_occupied_seats = set()
                camera.processing_error = None
                for seat in camera.seats.values():
                    seat.occupied = False
                    seat.seconds = 0.0
                    seat.last_seen = None
                    seat.pending_frames = 0
        self._clear_camera_preview(camera)

    def delete_camera(self, camera: CameraState) -> None:
        if not messagebox.askyesno(
            "Delete camera",
            f"Remove '{camera.name}' from the camera list? Its chair areas and "
            "saved reports will remain on disk.",
            parent=self.root,
        ):
            return
        if not self._persist_report(camera, force=True):
            return
        remaining = [item for item in self.cameras if item.id != camera.id]
        try:
            save_camera_configs(
                self.config_path,
                [
                    CameraConfig(item.id, item.name, item.source, item.enabled)
                    for item in remaining
                ],
            )
        except (OSError, ValueError) as error:
            messagebox.showerror(
                "Could not delete camera",
                str(error),
                parent=self.root,
            )
            return
        if self.crop_editor_camera_id == camera.id:
            self._reset_crop_drag(camera)
            camera.crop_draft_polygon = None
            camera.crop_draft_points.clear()
            camera.crop_draft_closed = False
            self.crop_editor_camera_id = None
            if self.crop_return_view is not None:
                self.view_mode, self.focus_camera_id = self.crop_return_view
            self.crop_return_view = None
        with camera.lock:
            camera.removed = True
            camera.enabled = False
            camera.inference_result = None
        self._close_camera_fullscreen(camera)
        with self.zone_configuration_lock:
            self.cameras = remaining
            self._invalidate_zone_ownership()
        if self.focus_camera_id == camera.id:
            self.focus_camera_id = next(
                (item.id for item in remaining if item.enabled),
                remaining[0].id if remaining else "",
            )
        self._render_camera_tiles()

    def _clear_camera_preview(self, camera: CameraState) -> None:
        if camera.canvas is not None and camera.frame_item is not None:
            camera.canvas.delete(camera.frame_item)
        camera.frame_item = None
        camera.photo = None
        camera.display_geometry = None
        camera.rendered_frame = None
        camera.raw_frame = None
        camera.latest_people = []
        if camera.fullscreen_canvas is not None:
            camera.fullscreen_canvas.delete("all")
            camera.fullscreen_canvas.create_text(
                20,
                20,
                anchor="nw",
                text=(
                    "Camera is off"
                    if not camera.enabled
                    else "Waiting for camera feed..."
                ),
                fill=MUTED,
                font=("Arial", 14),
                tags="fullscreen-status",
            )
            camera.fullscreen_photo = None
            camera.fullscreen_item = None

    def update_frames(self) -> None:
        if not self.running:
            return
        for camera in self.cameras:
            try:
                self._process_latest_frame(camera)
            except (RuntimeError, ValueError, cv2.error) as error:
                with camera.lock:
                    camera.processing_error = str(error)
            self._update_summary(camera)
        self._update_overview()
        self.root.after(50, self.update_frames)

    def _pose_refine_rfdetr_candidate(
        self,
        frame: np.ndarray,
        candidate: PersonBounds,
        zones: list[DeskZone],
        crop_polygon: CropPolygon | None = None,
    ) -> list[PersonBounds]:
        frame_height, frame_width = frame.shape[:2]
        crop_bounds = _padded_crop_bounds(candidate, frame_width, frame_height)
        if crop_bounds is None:
            return []
        left, top, right, bottom = crop_bounds
        crop = frame[top:bottom, left:right].copy()
        if crop_polygon is not None:
            polygon_points = polygon_pixel_points(
                crop_polygon,
                frame_width,
                frame_height,
            )
            local_points = np.asarray(
                [(x - left, y - top) for x, y in polygon_points],
                dtype=np.int32,
            )
            mask = np.zeros(crop.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [local_points], 255)
            crop[mask == 0] = 0
        result = self.model.predict(
            crop,
            imgsz=640,
            conf=0.10,
            verbose=False,
        )[0]
        if result.boxes is None or result.keypoints is None:
            return []

        seated_people: list[PersonBounds] = []
        pose_data = result.keypoints.data.tolist()
        for index, box in enumerate(result.boxes):
            if index >= len(pose_data):
                continue
            crop_x1, crop_y1, crop_x2, crop_y2 = (
                float(value) for value in box.xyxy[0].tolist()
            )
            bounds: PersonBounds = (
                crop_x1 + left,
                crop_y1 + top,
                crop_x2 + left,
                crop_y2 + top,
            )
            inside_chair_area = any(
                _person_overlaps_zone(bounds, zone, frame_width, frame_height)
                for zone in zones
            )
            if (
                inside_chair_area
                and is_sitting_pose(
                    pose_data[index],
                    bounds,
                    within_chair_area=True,
                )
                and not any(_boxes_match(bounds, item) for item in seated_people)
            ):
                seated_people.append(bounds)
        return seated_people

    def _inference_loop(self) -> None:
        fallback_cache: dict[
            str,
            tuple[tuple[int, int, int], float, list[PersonBounds], str | None],
        ] = {}
        while self.running:
            processed_any = False
            for camera in tuple(self.cameras):
                with self.zone_configuration_lock:
                    zone_revision = self.zone_configuration_revision
                    zone_priorities = self.zone_camera_priorities
                    zone_camera_ids = self.zone_camera_ids_by_label
                    with camera.lock:
                        if (
                            camera.removed
                            or not camera.enabled
                            or camera.latest_frame is None
                            or camera.sequence == camera.processed_sequence
                        ):
                            continue
                        frame = camera.latest_frame.copy()
                        capture_monotonic = camera.latest_capture_monotonic
                        captured_at = camera.latest_capture_time
                        sequence = camera.sequence
                        source_revision = camera.source_revision
                        crop_revision = camera.crop_revision
                        crop_polygon = camera.crop_polygon
                        configured_zones = list(camera.zones)
                        camera.processed_sequence = sequence
                zones = self._active_zones(
                    camera,
                    configured_zones,
                    priorities=zone_priorities,
                    camera_ids_by_label=zone_camera_ids,
                )
                inactive_zones = [
                    zone
                    for zone in configured_zones
                    if zone not in zones
                ]
                processed_any = True
                if capture_monotonic is None or captured_at is None:
                    with camera.lock:
                        camera.processing_error = (
                            f"{camera.label} frame is missing its capture time."
                        )
                    continue
                try:
                    frame_height, frame_width = frame.shape[:2]
                    inference_frame, left, top = _polygon_inference_crop(
                        frame,
                        crop_polygon,
                    )
                    result = self.model.predict(
                        inference_frame,
                        imgsz=self.inference_profile.imgsz,
                        conf=0.15,
                        verbose=False,
                    )[0]
                    people: list[PersonBounds] = []
                    pose_bounds: list[PersonBounds] = []
                    if result.boxes is not None and result.keypoints is not None:
                        pose_data = result.keypoints.data.tolist()
                        for index, box in enumerate(result.boxes):
                            if index >= len(pose_data):
                                continue
                            crop_x1, crop_y1, crop_x2, crop_y2 = (
                                float(value)
                                for value in box.xyxy[0].tolist()
                            )
                            bounds: PersonBounds = (
                                crop_x1 + left,
                                crop_y1 + top,
                                crop_x2 + left,
                                crop_y2 + top,
                            )
                            if (
                                crop_polygon is not None
                                and not _bounds_center_in_polygon(
                                    bounds,
                                    crop_polygon,
                                    frame_width,
                                    frame_height,
                                )
                            ):
                                continue
                            pose_bounds.append(bounds)
                            inside_chair_area = any(
                                _person_overlaps_zone(
                                    bounds,
                                    zone,
                                    frame_width,
                                    frame_height,
                                )
                                for zone in zones
                            )
                            inside_other_camera_zone = any(
                                _person_overlaps_zone(
                                    bounds,
                                    zone,
                                    frame_width,
                                    frame_height,
                                )
                                for zone in inactive_zones
                            )
                            if inside_other_camera_zone and not inside_chair_area:
                                continue
                            if is_sitting_pose(
                                _offset_pose_keypoints(
                                    pose_data[index],
                                    left,
                                    top,
                                ),
                                bounds,
                                within_chair_area=inside_chair_area,
                            ):
                                people.append(bounds)
                except (RuntimeError, ValueError, cv2.error) as error:
                    with camera.lock:
                        if (
                            camera.source_revision == source_revision
                            and camera.crop_revision == crop_revision
                            and self.zone_configuration_revision == zone_revision
                        ):
                            camera.processing_error = str(error)
                    continue
                fallback_error: str | None = None
                cached_fallback = fallback_cache.get(camera.id)
                analysis_revision = (
                    source_revision,
                    crop_revision,
                    zone_revision,
                )
                cache_age = (
                    capture_monotonic - cached_fallback[1]
                    if cached_fallback is not None
                    and cached_fallback[0] == analysis_revision
                    else None
                )
                cache_is_valid = (
                    cache_age is not None
                    and 0 <= cache_age <= RFDETR_FALLBACK_CACHE_SECONDS
                )
                if not zones:
                    fallback_cache.pop(camera.id, None)
                else:
                    now = time.monotonic()
                    if self.inference_profile.cpu_optimized:
                        should_run_fallback = (
                            now - self.last_cpu_fallback_attempt
                            >= self.inference_profile.rfdetr_fallback_interval_seconds
                        )
                        if should_run_fallback:
                            self.last_cpu_fallback_attempt = now
                    else:
                        should_run_fallback = not cache_is_valid or (
                            cache_age is not None
                            and cache_age
                            >= self.inference_profile.rfdetr_fallback_interval_seconds
                        )
                if zones and should_run_fallback:
                    try:
                        detections = self.person_detector.predict(
                            cv2.cvtColor(inference_frame, cv2.COLOR_BGR2RGB),
                            threshold=RFDETR_PERSON_CONFIDENCE,
                        )
                        candidates = _rfdetr_person_candidates(
                            detections,
                            self.person_class_id,
                            zones,
                            pose_bounds,
                            frame_width,
                            frame_height,
                            left,
                            top,
                            crop_polygon,
                        )
                        fallback_people: list[PersonBounds] = []
                        for candidate in candidates:
                            fallback_people.extend(
                                self._pose_refine_rfdetr_candidate(
                                    frame,
                                    candidate,
                                    zones,
                                    crop_polygon,
                                )
                            )
                        fallback_cache[camera.id] = (
                            analysis_revision,
                            capture_monotonic,
                            fallback_people,
                            None,
                        )
                        cached_fallback = fallback_cache[camera.id]
                        cache_is_valid = True
                    except (
                        RuntimeError,
                        ValueError,
                        cv2.error,
                        TypeError,
                        AttributeError,
                    ) as error:
                        fallback_error = f"RF-DETR fallback error: {error}"
                        fallback_cache[camera.id] = (
                            analysis_revision,
                            capture_monotonic,
                            [],
                            fallback_error,
                        )
                        cached_fallback = fallback_cache[camera.id]
                        cache_is_valid = True
                if cache_is_valid and cached_fallback is not None:
                    fallback_error = cached_fallback[3]
                    for bounds in cached_fallback[2]:
                        if not any(_boxes_match(bounds, item) for item in pose_bounds):
                            if not any(_boxes_match(bounds, item) for item in people):
                                people.append(bounds)
                with camera.lock:
                    if (
                        not self.running
                        or camera.removed
                        or not camera.enabled
                        or camera.source_revision != source_revision
                        or camera.crop_revision != crop_revision
                        or self.zone_configuration_revision != zone_revision
                    ):
                        continue
                    camera.inference_result = (
                        sequence,
                        frame,
                        capture_monotonic,
                        captured_at,
                        people,
                        fallback_error,
                    )
            if not processed_any:
                time.sleep(0.01)

    def _process_latest_frame(self, camera: CameraState) -> None:
        with camera.lock:
            detection = camera.inference_result
            if detection is None:
                return
            camera.inference_result = None
            (
                _,
                frame,
                capture_monotonic,
                captured_at,
                people,
                inference_error,
            ) = detection
            if not camera.enabled:
                return
            camera.processing_error = inference_error

        camera.raw_frame = frame
        camera.latest_people = people
        elapsed = (
            None
            if camera.last_sample_monotonic is None
            else capture_monotonic - camera.last_sample_monotonic
        )
        if captured_at.date().isoformat() != camera.report["date"]:
            self._persist_report(camera, force=True)
            people = []
            camera.heatmap = None
            zones_path, report_path = _camera_paths(
                self.project_dir,
                camera.id,
                captured_at.date(),
            )
            zones = load_desk_zones(zones_path)
            with self.zone_configuration_lock:
                with camera.lock:
                    camera.zones_path = zones_path
                    camera.report_path = report_path
                    camera.zones = zones
                self._invalidate_zone_ownership()
            camera.seats = {
                zone["name"]: camera.seats.get(zone["name"], SeatState())
                for zone in zones
            }
            camera.report = load_daily_report(
                camera.report_path,
                captured_at.date(),
                [zone["name"] for zone in zones],
            )
            camera.last_sample_monotonic = None
            camera.last_sample_time = None
            camera.last_occupied_seats = set()
            elapsed = None

        valid_elapsed = (
            elapsed
            if (
                elapsed is not None
                and 0 < elapsed <= self.inference_profile.max_sample_gap_seconds
            )
            else 0.0
        )
        if valid_elapsed == 0:
            for seat in camera.seats.values():
                if not seat.occupied:
                    seat.pending_frames = 0
        active_zones = self._active_zones(camera)
        self._update_seats(
            camera,
            people,
            capture_monotonic,
            valid_elapsed,
            frame.shape[1],
            frame.shape[0],
            active_zones,
        )
        active_names = {zone["name"] for zone in active_zones}
        current_occupied = {
            name
            for name, state in camera.seats.items()
            if name in active_names and state.occupied
        }
        if active_zones:
            add_sampled_interval(
                camera.report,
                camera.last_sample_time,
                captured_at,
                camera.last_occupied_seats,
                elapsed,
                self.inference_profile.max_sample_gap_seconds,
                current_occupied,
            )
        camera.last_sample_monotonic = capture_monotonic
        camera.last_sample_time = captured_at
        camera.last_occupied_seats = current_occupied

        self._show_frame(
            camera,
            self._compose_camera_frame(
                camera,
                frame,
                people,
                accumulate_heatmap=camera.show_heatmap,
            ),
        )
        self._persist_report(camera)

    def _update_seats(
        self,
        camera: CameraState,
        people: list[tuple[float, float, float, float]],
        now: float,
        elapsed: float,
        frame_width: int,
        frame_height: int,
        zones: list[DeskZone],
    ) -> None:
        candidates_by_zone: dict[str, list[tuple[float, float]]] = {
            zone["name"]: [] for zone in zones
        }
        active_names = set(candidates_by_zone)
        for name, state in camera.seats.items():
            if name not in active_names:
                state.occupied = False
                state.seconds = 0.0
                state.last_seen = None
                state.pending_frames = 0
        for bounds in people:
            center_x = (bounds[0] + bounds[2]) / 2
            center_y = (bounds[1] + bounds[3]) / 2
            matches: list[tuple[float, str]] = []
            for zone in zones:
                x1, y1, x2, y2 = zone_pixel_bounds(
                    zone,
                    frame_width,
                    frame_height,
                )
                if _person_overlaps_zone(
                    bounds,
                    zone,
                    frame_width,
                    frame_height,
                ):
                    zone_center_x = (x1 + x2) / 2
                    zone_center_y = (y1 + y2) / 2
                    distance = math.hypot(
                        (center_x - zone_center_x) / max(1, x2 - x1),
                        (center_y - zone_center_y) / max(1, y2 - y1),
                    )
                    matches.append((distance, zone["name"]))
            if matches:
                distance, name = min(matches)
                candidates_by_zone[name].append((distance, center_y))

        for zone in zones:
            name = zone["name"]
            state = camera.seats.setdefault(name, SeatState())
            candidates = candidates_by_zone[name]
            if candidates:
                state.pending_frames += 1
                state.last_seen = now
                if state.occupied or state.pending_frames >= 2:
                    state.occupied = True
                    state.seconds += elapsed
            else:
                state.pending_frames = 0
                if (
                    state.occupied
                    and state.last_seen is not None
                    and now - state.last_seen <= OCCUPANCY_RELEASE_GRACE_SECONDS
                ):
                    state.seconds += elapsed
                else:
                    state.occupied = False
                    state.seconds = 0.0
                    state.last_seen = None

    def _draw_zones(
        self,
        camera: CameraState,
        frame: np.ndarray,
        people: list[PersonBounds],
    ) -> None:
        frame_height, frame_width = frame.shape[:2]
        for x1, y1, x2, y2 in people:
            bounds = tuple(int(round(value)) for value in (x1, y1, x2, y2))
            cv2.rectangle(frame, bounds[:2], bounds[2:], (34, 197, 94), 2)
            cv2.putText(
                frame,
                "SITTING",
                (bounds[0], max(18, bounds[1] - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (34, 197, 94),
                2,
                cv2.LINE_AA,
            )
        for zone in camera.zones:
            x1, y1, x2, y2 = zone_pixel_bounds(zone, frame_width, frame_height)
            state = camera.seats.setdefault(zone["name"], SeatState())
            is_active = self._preferred_camera_id(zone["name"]) in (
                None,
                camera.id,
            )
            color = (
                (70, 190, 120)
                if state.occupied and is_active
                else (0, 210, 255)
                if is_active
                else (128, 128, 128)
            )
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            if self.setup_mode:
                for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                    cv2.circle(
                        frame,
                        (min(max(x, 0), frame_width - 1), min(max(y, 0), frame_height - 1)),
                        6,
                        (0, 209, 255),
                        thickness=-1,
                    )

    def _draw_zone_labels(
        self,
        camera: CameraState,
        displayed_frame: np.ndarray,
        source_width: int,
        source_height: int,
    ) -> None:
        display_height, display_width = displayed_frame.shape[:2]
        scale_x = display_width / source_width
        scale_y = display_height / source_height
        name_scale = 0.32
        total_scale = 0.32
        padding = 2

        for zone in camera.zones:
            x1, y1, _, _ = zone_pixel_bounds(zone, source_width, source_height)
            preferred_id = self._preferred_camera_id(zone["name"])
            if preferred_id is not None and preferred_id != camera.id:
                preferred_camera = self._camera_by_id(preferred_id)
                lines = (
                    (zone["name"], name_scale),
                    (
                        f"PRIMARY: {preferred_camera.name if preferred_camera else preferred_id}",
                        total_scale,
                    ),
                )
            else:
                lines = (
                    (zone["name"], name_scale),
                    (
                        self._format_duration(
                            camera.report["seats"].get(zone["name"], 0.0)
                        ),
                        total_scale,
                    ),
                )
            text_sizes = [
                cv2.getTextSize(
                    text,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    1,
                )
                for text, font_scale in lines
            ]
            label_width = max(size[0][0] for size in text_sizes) + padding * 2
            label_height = (
                sum(size[0][1] + size[1] for size in text_sizes)
                + padding * 2
                + 1
            )
            label_left = min(
                max(0, round(x1 * scale_x)),
                max(0, display_width - label_width),
            )
            zone_top = round(y1 * scale_y)
            label_top = max(0, zone_top - label_height - 1)
            label_bottom = min(display_height - 1, label_top + label_height)
            is_active = preferred_id in (None, camera.id)
            color = (
                (70, 190, 120)
                if camera.seats[zone["name"]].occupied and is_active
                else (0, 210, 255)
                if is_active
                else (128, 128, 128)
            )
            cv2.rectangle(
                displayed_frame,
                (label_left, label_top),
                (label_left + label_width, label_bottom),
                (18, 28, 44),
                thickness=-1,
            )
            cv2.rectangle(
                displayed_frame,
                (label_left, label_top),
                (label_left + label_width, label_bottom),
                color,
                thickness=1,
            )
            text_y = label_top + padding
            for (text, font_scale), (text_size, baseline) in zip(
                lines,
                text_sizes,
            ):
                text_y += text_size[1]
                cv2.putText(
                    displayed_frame,
                    text,
                    (label_left + padding, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    (245, 248, 255),
                    1,
                    cv2.LINE_AA,
                )
                text_y += baseline

    def _prepare_display_image(
        self,
        camera: CameraState,
        frame: np.ndarray,
        target_width: int,
        target_height: int,
    ) -> tuple[Image.Image, int, int]:
        frame_height, frame_width = frame.shape[:2]
        scale = min(target_width / frame_width, target_height / frame_height)
        shown_width = max(1, int(frame_width * scale))
        shown_height = max(1, int(frame_height * scale))
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image = image.resize(
            (shown_width, shown_height),
            Image.Resampling.BILINEAR,
        )
        displayed_frame = cv2.cvtColor(
            np.asarray(image).copy(),
            cv2.COLOR_RGB2BGR,
        )
        crop_points: tuple[tuple[int, int], ...] = ()
        crop_is_closed = False
        if self.crop_editor_camera_id == camera.id and camera.crop_draft_points:
            crop_points = tuple(
                (
                    min(shown_width - 1, max(0, int(x * shown_width))),
                    min(shown_height - 1, max(0, int(y * shown_height))),
                )
                for x, y in camera.crop_draft_points
            )
            crop_is_closed = camera.crop_draft_closed
        else:
            crop = (
                camera.crop_draft_polygon
                if self.crop_editor_camera_id == camera.id
                else camera.crop_polygon
            )
            if crop is not None:
                crop_points = polygon_pixel_points(crop, shown_width, shown_height)
                crop_is_closed = True
        if crop_points:
            original_frame = displayed_frame
            if crop_is_closed and len(crop_points) >= 3:
                mask = np.zeros((shown_height, shown_width), dtype=np.uint8)
                cv2.fillPoly(
                    mask,
                    [np.asarray(crop_points, dtype=np.int32)],
                    255,
                )
                displayed_frame = cv2.convertScaleAbs(
                    original_frame,
                    alpha=0.35,
                )
                displayed_frame[mask > 0] = original_frame[mask > 0]
            if len(crop_points) >= 2:
                cv2.polylines(
                    displayed_frame,
                    [np.asarray(crop_points, dtype=np.int32)],
                    isClosed=crop_is_closed,
                    color=(0, 255, 255),
                    thickness=2,
                )
            for point in crop_points:
                cv2.circle(displayed_frame, point, 4, (255, 0, 255), -1)
        self._draw_zone_labels(
            camera,
            displayed_frame,
            frame_width,
            frame_height,
        )
        return (
            Image.fromarray(cv2.cvtColor(displayed_frame, cv2.COLOR_BGR2RGB)),
            shown_width,
            shown_height,
        )

    def _show_frame(self, camera: CameraState, frame: np.ndarray) -> None:
        camera.rendered_frame = frame
        if camera.canvas is not None and not camera.collapsed:
            target_width = max(1, camera.canvas.winfo_width())
            target_height = max(1, camera.canvas.winfo_height())
            frame_height, frame_width = frame.shape[:2]
            image, shown_width, shown_height = self._prepare_display_image(
                camera,
                frame,
                target_width,
                target_height,
            )
            camera.photo = ImageTk.PhotoImage(image=image)
            offset_x = (target_width - shown_width) // 2
            offset_y = (target_height - shown_height) // 2
            camera.display_geometry = (
                offset_x,
                offset_y,
                shown_width,
                shown_height,
                frame_width,
                frame_height,
            )
            if camera.frame_item is None:
                camera.frame_item = camera.canvas.create_image(
                    offset_x,
                    offset_y,
                    image=camera.photo,
                    anchor="nw",
                )
            else:
                camera.canvas.coords(camera.frame_item, offset_x, offset_y)
                camera.canvas.itemconfigure(camera.frame_item, image=camera.photo)
            camera.canvas.tag_lower(camera.frame_item)
        self._render_fullscreen_frame(camera)

    def _update_summary(self, camera: CameraState) -> None:
        with camera.lock:
            resolution = camera.resolution
        resolution_text = (
            f"RES {resolution[0]}x{resolution[1]}"
            if resolution is not None
            else "RES --"
        )
        for label in (
            camera.resolution_label,
            camera.fullscreen_resolution_label,
        ):
            if label is not None:
                label.configure(text=resolution_text)
        if camera.summary_label is None or camera.users_table is None:
            return
        all_zone_names = [zone["name"] for zone in camera.zones]
        active_zone_names = {
            zone["name"] for zone in self._active_zones(camera)
        }
        seat_names = [
            name for name in all_zone_names if name in active_zone_names
        ]
        summary = summarize_daily_report(camera.report, seat_names)
        occupied_count = sum(
            camera.seats[name].occupied
            for name in seat_names
            if name in camera.seats
        )
        total_count = len(seat_names)
        available_count = total_count - occupied_count
        occupancy_percent = (
            occupied_count / total_count * 100 if total_count else 0.0
        )
        camera.summary_label.configure(
            text=(
                f"Occupied {occupied_count} / {total_count}   "
                f"Available {available_count}   "
                f"Occupancy {occupancy_percent:.1f}%\n"
                f"{REPORT_WINDOW_LABEL} average: "
                f"{summary['average_occupied_seats']:.2f} chairs   "
                f"| seat time: "
                f"{self._format_duration(summary['total_occupied_seconds'])} "
                f"| monitored: {self._format_duration(summary['monitored_seconds'])} "
                f"| coverage: {summary['window_coverage_percent']:.1f}% "
                f"| max gap: {self.inference_profile.max_sample_gap_seconds:.0f}s "
                f"| gaps excluded: {camera.report['skipped_gaps']}"
            )
        )
        if camera.occupancy_bar is not None:
            bar_width = max(1, camera.occupancy_bar.winfo_width())
            fill_width = int(bar_width * occupancy_percent / 100)
            camera.occupancy_bar.coords(
                "occupancy-track",
                0,
                0,
                bar_width,
                8,
            )
            camera.occupancy_bar.coords(
                "occupancy-fill",
                0,
                0,
                fill_width,
                8,
            )
            camera.occupancy_bar.itemconfigure(
                "occupancy-fill",
                fill=SUCCESS if occupancy_percent else PRIMARY,
            )
        if camera.status_label is not None:
            with camera.lock:
                latest_capture = camera.latest_capture_monotonic
                latest_capture_time = camera.latest_capture_time
                enabled = camera.enabled
                connection_status = camera.connection_status
                processing_error = camera.processing_error
            if camera.feedback_label is not None:
                feedback_text = camera.feedback_label.cget("text")
                if processing_error is not None:
                    camera.feedback_label.configure(
                        text=f"Detection error: {processing_error}",
                        fg=DANGER,
                    )
                elif feedback_text.startswith("Detection error: "):
                    camera.feedback_label.configure(text="", fg=WARNING)
            if not enabled:
                camera.status_label.configure(text="● OFF", fg=MUTED)
                self._clear_camera_preview(camera)
            elif latest_capture is None:
                camera.status_label.configure(
                    text=f"● {connection_status.upper()}",
                    fg=WARNING if "retry" in connection_status.lower() else MUTED,
                )
            elif time.monotonic() - latest_capture > MAX_SAMPLE_GAP_SECONDS:
                camera.status_label.configure(
                    text="● DELAYED",
                    fg=WARNING,
                )
            elif processing_error is not None:
                camera.status_label.configure(
                    text="● DETECTION ERROR",
                    fg=DANGER,
                )
            else:
                camera.status_label.configure(
                    text="● LIVE" if connection_status == "LIVE" else connection_status,
                    fg=SUCCESS if connection_status == "LIVE" else PRIMARY,
                )
            if camera.timestamp_label is not None:
                camera.timestamp_label.configure(
                    text=(
                        latest_capture_time.strftime("%d %b %Y | %H:%M:%S")
                        if latest_capture_time is not None
                        else "Waiting for video"
                    )
                )
        if not camera.show_users_table:
            return
        table = camera.users_table
        table.configure(height=min(max(len(all_zone_names), 2), 6))
        rows: list[tuple[str, str, str, str, str]] = []
        if not all_zone_names:
            rows.append(
                (
                    "row-0",
                    "—",
                    "No chair areas configured",
                    "—",
                    "—",
                )
            )
        for index, name in enumerate(all_zone_names):
            preferred_id = self._preferred_camera_id(name)
            if preferred_id is not None and preferred_id != camera.id:
                preferred_camera = self._camera_by_id(preferred_id)
                primary_name = (
                    preferred_camera.name if preferred_camera else preferred_id
                )
                rows.append(
                    (
                        f"row-{index}",
                        name,
                        f"PRIMARY: {primary_name}",
                        "—",
                        "—",
                    )
                )
                continue
            seat = camera.seats.setdefault(name, SeatState())
            reported_seconds = camera.report["seats"].get(name, 0.0)
            rows.append(
                (
                    f"row-{index}",
                    name,
                    "SITTING" if seat.occupied else "EMPTY",
                    self._format_duration(seat.seconds) if seat.occupied else "—",
                    self._format_duration(reported_seconds),
                )
            )
        expected_ids = {row[0] for row in rows}
        for item_id in table.get_children():
            if item_id not in expected_ids:
                table.delete(item_id)
        for item_id, user, status, current_stay, today_total in rows:
            values = (user, status, current_stay, today_total)
            tag = (
                "occupied"
                if status == "SITTING"
                else "ignored"
                if status.startswith("PRIMARY:")
                else "empty"
            )
            if table.exists(item_id):
                table.item(item_id, values=values, tags=(tag,))
            else:
                table.insert(
                    "",
                    "end",
                    iid=item_id,
                    values=values,
                    tags=(tag,),
                )

    def _update_overview(self) -> None:
        total_cameras = len(self.cameras)
        now = time.monotonic()
        live_cameras = 0
        total_chairs = 0
        occupied_chairs = 0
        for camera in self.cameras:
            with camera.lock:
                live = (
                    camera.enabled
                    and camera.connection_status == "LIVE"
                    and camera.latest_capture_monotonic is not None
                    and now - camera.latest_capture_monotonic
                    <= MAX_SAMPLE_GAP_SECONDS
                )
            live_cameras += live
            active_zones = self._active_zones(camera)
            total_chairs += len(active_zones)
            occupied_chairs += sum(
                camera.seats[name].occupied
                for name in (zone["name"] for zone in active_zones)
                if name in camera.seats
            )
        available_chairs = total_chairs - occupied_chairs
        occupancy_percent = (
            occupied_chairs / total_chairs * 100 if total_chairs else 0.0
        )
        self.overview_values["CAMERAS"].configure(
            text=f"{live_cameras} / {total_cameras} live"
        )
        self.overview_values["TOTAL CHAIRS"].configure(
            text=f"{total_chairs} configured"
        )
        self.overview_values["OCCUPIED"].configure(
            text=f"{occupied_chairs} active"
        )
        self.overview_values["AVAILABLE"].configure(
            text=f"{available_chairs} open"
        )
        self.overview_values["OCCUPANCY"].configure(
            text=f"{occupancy_percent:.1f}%"
        )
        if live_cameras:
            self.live_status_label.configure(text="● LIVE", fg=SUCCESS)
        elif total_cameras:
            self.live_status_label.configure(text="● CONNECTING", fg=WARNING)
        else:
            self.live_status_label.configure(text="● NO CAMERAS", fg=MUTED)

    def _persist_report(self, camera: CameraState, force: bool = False) -> bool:
        now = time.monotonic()
        if (
            not force
            and now - camera.last_report_save_monotonic < 60
        ):
            return True
        try:
            save_daily_report(camera.report_path, camera.report)
        except OSError as error:
            camera.last_report_save_monotonic = now
            messagebox.showerror(
                f"Could not save {camera.label} report",
                f"Could not write {camera.report_path}: {error}",
                parent=self.root,
            )
            return False
        camera.last_report_save_monotonic = now
        return True

    def export_report(self, camera: CameraState) -> None:
        destination = filedialog.asksaveasfilename(
            parent=self.root,
            title=f"Download {camera.label} chair report",
            initialfile=f"seat_occupancy_{camera.id}_{camera.report['date']}.csv",
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv")],
        )
        if not destination:
            return
        try:
            write_daily_report_csv(
                Path(destination),
                camera.report,
                [
                    zone["name"]
                    for zone in self._active_zones(camera)
                ],
                camera.label,
                self.inference_profile.max_sample_gap_seconds,
            )
        except OSError as error:
            messagebox.showerror(
                f"Could not export {camera.label} report",
                f"Could not write the CSV file: {error}",
                parent=self.root,
            )

    def toggle_setup(self) -> None:
        if self.crop_editor_camera_id is not None:
            camera = self._camera_by_id(self.crop_editor_camera_id)
            if camera is not None:
                self._set_status(camera, "Save or cancel the crop edit before chair setup.")
            return
        self.setup_mode = not self.setup_mode
        self.setup_button.configure(
            text="FINISH SETUP" if self.setup_mode else "SET CHAIR AREAS"
        )
        for camera in self.cameras:
            if camera.canvas is None:
                continue
            visibility = (
                "normal"
                if self.setup_mode
                and camera.enabled
                and camera.id == self.focus_camera_id
                else "hidden"
            )
            camera.canvas.itemconfigure(camera.hint_background, state=visibility)
            camera.canvas.itemconfigure(camera.hint_text, state=visibility)
            if visibility == "normal":
                camera.canvas.tag_raise(camera.hint_background)
                camera.canvas.tag_raise(camera.hint_text)
            elif camera.id == self.focus_camera_id and self.setup_mode:
                self._set_status(camera, "Enable this camera to edit chair areas.")
            else:
                self._reset_drag(camera)

    def _point_from_canvas(
        self,
        camera: CameraState,
        event: tk.Event,
    ) -> tuple[int, int, int, int] | None:
        geometry = camera.display_geometry
        if geometry is None:
            return None
        offset_x, offset_y, shown_width, shown_height, frame_width, frame_height = (
            geometry
        )
        x = event.x - offset_x
        y = event.y - offset_y
        if not (0 <= x < shown_width and 0 <= y < shown_height):
            return None
        return (
            min(frame_width - 1, int(x * frame_width / shown_width)),
            min(frame_height - 1, int(y * frame_height / shown_height)),
            frame_width,
            frame_height,
        )

    def _canvas_bounds(
        self,
        camera: CameraState,
        bounds: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int,
    ) -> tuple[float, float, float, float]:
        if camera.display_geometry is None:
            raise RuntimeError(f"{camera.label} display geometry is unavailable.")
        offset_x, offset_y, shown_width, shown_height, _, _ = (
            camera.display_geometry
        )
        x1, y1, x2, y2 = bounds
        return (
            offset_x + x1 * shown_width / frame_width,
            offset_y + y1 * shown_height / frame_height,
            offset_x + x2 * shown_width / frame_width,
            offset_y + y2 * shown_height / frame_height,
        )

    def _find_drag_target(
        self,
        camera: CameraState,
        point: tuple[int, int, int, int],
    ) -> tuple[DeskZone, str] | None:
        x, y, frame_width, frame_height = point
        geometry = camera.display_geometry
        if geometry is None:
            return None
        _, _, shown_width, shown_height, _, _ = geometry
        tolerance_x = max(8, int(12 * frame_width / shown_width))
        tolerance_y = max(8, int(12 * frame_height / shown_height))
        for zone in reversed(camera.zones):
            x1, y1, x2, y2 = zone_pixel_bounds(zone, frame_width, frame_height)
            corners = (
                ("nw", x1, y1),
                ("ne", x2, y1),
                ("sw", x1, y2),
                ("se", x2, y2),
            )
            matching_corners = [
                (
                    abs(x - corner_x) / tolerance_x
                    + abs(y - corner_y) / tolerance_y,
                    corner,
                )
                for corner, corner_x, corner_y in corners
                if abs(x - corner_x) <= tolerance_x
                and abs(y - corner_y) <= tolerance_y
            ]
            if matching_corners:
                return zone, min(matching_corners)[1]
            if x1 <= x <= x2 and y1 <= y <= y2:
                return zone, "move"
        return None

    def _drag_bounds(
        self,
        camera: CameraState,
        point: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int]:
        if camera.drag_start is None:
            raise RuntimeError("No chair-area drag is active.")
        start_x, start_y, frame_width, frame_height = camera.drag_start
        x, y, current_width, current_height = point
        if (frame_width, frame_height) != (current_width, current_height):
            raise ValueError("Camera size changed during chair-area editing.")
        if camera.drag_initial_bounds is not None:
            if camera.drag_mode == "move":
                return move_bounds(
                    camera.drag_initial_bounds,
                    x - start_x,
                    y - start_y,
                    frame_width,
                    frame_height,
                )
            if camera.drag_mode in {"nw", "ne", "sw", "se"}:
                return resize_bounds(
                    camera.drag_initial_bounds,
                    camera.drag_mode,
                    x,
                    y,
                    frame_width,
                    frame_height,
                )
        return (
            min(start_x, x),
            min(start_y, y),
            max(start_x, x),
            max(start_y, y),
        )

    def _reset_drag(self, camera: CameraState) -> None:
        camera.drag_start = None
        camera.drag_mode = None
        camera.drag_zone_name = None
        camera.drag_initial_bounds = None
        if camera.draft_item is not None and camera.canvas is not None:
            camera.canvas.delete(camera.draft_item)
        camera.draft_item = None

    def _reset_crop_drag(self, camera: CameraState) -> None:
        camera.crop_gesture_start = None
        camera.crop_last_canvas_point = None
        camera.crop_mouse_down = False
        camera.crop_gesture_moved = False

    def _crop_points_near(
        self,
        camera: CameraState,
        point: tuple[int, int, int, int],
        target: tuple[float, float],
    ) -> bool:
        if camera.display_geometry is None:
            return False
        _, _, shown_width, shown_height, frame_width, frame_height = (
            camera.display_geometry
        )
        target_x = target[0] * frame_width
        target_y = target[1] * frame_height
        return (
            abs(point[0] - target_x) * shown_width / frame_width <= 14
            and abs(point[1] - target_y) * shown_height / frame_height <= 14
        )

    def _append_crop_point(
        self,
        camera: CameraState,
        point: tuple[int, int, int, int],
    ) -> None:
        normalized_point = (point[0] / point[2], point[1] / point[3])
        if not camera.crop_draft_points or camera.crop_draft_points[-1] != normalized_point:
            camera.crop_draft_points.append(normalized_point)

    def begin_zone_drag(self, camera: CameraState, event: tk.Event) -> None:
        if self.crop_editor_camera_id == camera.id:
            point = self._point_from_canvas(camera, event)
            if point is None:
                return
            if camera.crop_draft_closed:
                camera.crop_draft_polygon = None
                camera.crop_draft_points.clear()
                camera.crop_draft_closed = False
            elif camera.crop_draft_polygon is not None:
                camera.crop_draft_polygon = None
                camera.crop_draft_points.clear()
            if (
                len(camera.crop_draft_points) >= 3
                and self._crop_points_near(
                    camera,
                    point,
                    camera.crop_draft_points[0],
                )
            ):
                self._close_camera_crop_polygon(camera)
                return
            self._append_crop_point(camera, point)
            camera.crop_mouse_down = True
            camera.crop_gesture_moved = False
            camera.crop_gesture_start = point
            camera.crop_last_canvas_point = (event.x, event.y)
            self._render_crop_editor_preview(camera)
            return
        if (
            not self.setup_mode
            or camera.id != self.focus_camera_id
            or camera.canvas is None
        ):
            return
        point = self._point_from_canvas(camera, event)
        if point is None:
            return
        camera.drag_start = point
        camera.drag_mode = "draw"
        camera.drag_zone_name = None
        camera.drag_initial_bounds = None
        selected_zone = self._find_drag_target(camera, point)
        if selected_zone is not None:
            zone, camera.drag_mode = selected_zone
            camera.drag_zone_name = zone["name"]
            camera.drag_initial_bounds = zone_pixel_bounds(
                zone,
                point[2],
                point[3],
            )
        initial_bounds = camera.drag_initial_bounds or (
            point[0],
            point[1],
            point[0],
            point[1],
        )
        if camera.draft_item is not None:
            camera.canvas.delete(camera.draft_item)
        camera.draft_item = camera.canvas.create_rectangle(
            *self._canvas_bounds(camera, initial_bounds, point[2], point[3]),
            outline="#ffd166",
            width=3,
            dash=(6, 3),
        )

    def update_zone_drag(self, camera: CameraState, event: tk.Event) -> None:
        if self.crop_editor_camera_id == camera.id:
            if (
                not camera.crop_mouse_down
                or camera.crop_gesture_start is None
                or camera.crop_last_canvas_point is None
            ):
                return
            point = self._point_from_canvas(camera, event)
            if point is None:
                return
            start = camera.crop_gesture_start
            if (start[2], start[3]) != (point[2], point[3]):
                self._reset_crop_drag(camera)
                self._set_status(camera, "Camera size changed; draw the crop again.")
                return
            previous_x, previous_y = camera.crop_last_canvas_point
            if math.hypot(event.x - previous_x, event.y - previous_y) >= 4:
                self._append_crop_point(camera, point)
                camera.crop_last_canvas_point = (event.x, event.y)
                camera.crop_gesture_moved = True
                self._render_crop_editor_preview(camera)
            return
        if (
            not self.setup_mode
            or camera.id != self.focus_camera_id
            or camera.drag_start is None
            or camera.draft_item is None
            or camera.canvas is None
        ):
            return
        point = self._point_from_canvas(camera, event)
        if point is None:
            return
        try:
            bounds = self._drag_bounds(camera, point)
        except ValueError:
            return
        camera.canvas.coords(
            camera.draft_item,
            *self._canvas_bounds(camera, bounds, point[2], point[3]),
        )

    def finish_zone_drag(self, camera: CameraState, event: tk.Event) -> None:
        if self.crop_editor_camera_id == camera.id:
            if not camera.crop_mouse_down or camera.crop_gesture_start is None:
                return
            point = self._point_from_canvas(camera, event)
            if point is None:
                self._reset_crop_drag(camera)
                self._set_status(camera, "Keep polygon points inside the camera image.")
                return
            start = camera.crop_gesture_start
            if (start[2], start[3]) != (point[2], point[3]):
                self._reset_crop_drag(camera)
                self._set_status(camera, "Camera size changed; draw the crop again.")
                return
            was_freehand = camera.crop_gesture_moved
            self._append_crop_point(camera, point)
            self._reset_crop_drag(camera)
            if was_freehand and len(camera.crop_draft_points) >= 3:
                self._close_camera_crop_polygon(camera)
            elif was_freehand:
                self._set_status(
                    camera,
                    "Add more points, or click CLOSE POLYGON after three points.",
                )
            else:
                self._render_crop_editor_preview(camera)
                self._set_status(camera, "Point added; continue, close, or undo.")
            return
        if (
            not self.setup_mode
            or camera.id != self.focus_camera_id
            or camera.drag_start is None
        ):
            return
        point = self._point_from_canvas(camera, event)
        if point is None:
            self._reset_drag(camera)
            return
        start = camera.drag_start
        if (start[2], start[3]) != (point[2], point[3]):
            self._reset_drag(camera)
            self._set_status(camera, "Camera size changed; start the edit again.")
            return
        try:
            bounds = self._drag_bounds(camera, point)
        except ValueError:
            self._reset_drag(camera)
            self._set_status(camera, "Camera size changed; start the edit again.")
            return
        name = camera.drag_zone_name
        is_edit = camera.drag_initial_bounds is not None
        self._reset_drag(camera)
        x1, y1, x2, y2 = bounds
        if not is_edit and (
            x2 - x1 < MIN_ZONE_SIZE_PIXELS or y2 - y1 < MIN_ZONE_SIZE_PIXELS
        ):
            self._set_status(camera, "Area too small; drag a larger chair area.")
            return

        if not is_edit:
            answer = simpledialog.askstring(
                f"Name chair area for {camera.label}",
                "Enter a short seat name:",
                parent=self.root,
            )
            if answer is None:
                return
            name = answer.strip()
            if not name:
                self._set_status(camera, "Seat name cannot be empty.")
                return
            existing = next(
                (
                    zone
                    for zone in camera.zones
                    if zone["name"].casefold() == name.casefold()
                ),
                None,
            )
            if existing is not None:
                name = existing["name"]
        if name is None:
            raise RuntimeError("Edited chair area is missing its name.")

        frame_width, frame_height = point[2], point[3]
        new_zone: DeskZone = {
            "name": name,
            "bounds": (
                x1 / frame_width,
                y1 / frame_height,
                x2 / frame_width,
                y2 / frame_height,
            ),
        }
        updated_zones = [
            zone
            for zone in camera.zones
            if zone["name"].casefold() != name.casefold()
        ]
        updated_zones.append(new_zone)
        try:
            save_desk_zones(camera.zones_path, updated_zones)
        except OSError as error:
            messagebox.showerror(
                f"Could not save {camera.label} chair area",
                f"Could not write {camera.zones_path}: {error}",
                parent=self.root,
            )
            return
        with self.zone_configuration_lock:
            with camera.lock:
                camera.zones = updated_zones
            self._invalidate_zone_ownership()
        camera.seats.setdefault(name, SeatState())
        self._set_status(
            camera,
            f"Adjusted '{name}'." if is_edit else f"Saved '{name}'.",
        )

    def _set_status(self, camera: CameraState, text: str) -> None:
        if camera.feedback_label is not None:
            camera.feedback_label.configure(text=text, fg=WARNING)

    def run(self) -> None:
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.stop()

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        self._close_zone_collage_window()
        for camera in self.cameras:
            self._persist_report(camera, force=True)
            self._close_camera_fullscreen(camera)
        self.root.destroy()

    @staticmethod
    def _format_duration(seconds: float) -> str:
        total_seconds = max(0, int(seconds))
        hours, remainder = divmod(total_seconds, 3600)
        minutes, seconds_part = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"
        return f"{minutes:02d}:{seconds_part:02d}"
