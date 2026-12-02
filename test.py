from ultralytics import YOLO, YOLOE
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog
import os
import math
import numpy as np
from PIL import Image, ImageTk
from pathlib import Path
from datetime import date, datetime
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import deque
from typing import TypedDict
from seat_reporting import (
    REPORT_WINDOW_LABEL,
    add_sampled_interval,
    load_daily_report,
    save_daily_report,
    summarize_daily_report,
    write_daily_report_csv,
)
from chair_zone_geometry import move_bounds, resize_bounds
from chair_zone_config import DeskZone, load_desk_zones, save_desk_zones, zone_pixel_bounds
from camera_config import load_camera_configs
from camera_source_config import load_camera_sources

project_dir = Path(__file__).resolve().parent
env_file = Path(__file__).resolve().parent / ".env"
if env_file.is_file():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        normalized_key = key.strip()
        if (
            separator
            and normalized_key != "CCTV_RTSP_URL"
            and not (
                normalized_key.startswith("CCTV_RTSP_URL_")
                and normalized_key[14:].isdigit()
            )
        ):
            os.environ.setdefault(normalized_key, value.strip().strip("\"'"))

camera_config_path = project_dir / "camera_sources.json"
camera_sources = (
    [] if camera_config_path.exists() else load_camera_sources(env_file)
)
camera_configs = load_camera_configs(camera_config_path, camera_sources)
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
from multi_camera_chair_monitor import run_multi_camera_chair_monitor

run_multi_camera_chair_monitor(camera_configs, project_dir, camera_config_path)
raise SystemExit(0)

camera_source = camera_sources[0] if camera_sources else ""
import torch
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES

model = YOLOE("yoloe-26s-seg-pf.pt")
phone_labels = {
    "phone",
    "cell phone",
    "cellphone",
    "cellular phone",
    "cellular telephone",
    "mobile phone",
    "smart phone",
    "smartphone",
}
phone_class_ids = [
    class_id
    for class_id, name in model.names.items()
    if phone_labels.intersection(
        synonym.strip().lower().replace("_", " ")
        for synonym in name.split("/")
    )
]
if not phone_class_ids:
    raise ValueError("The model vocabulary does not contain a phone label.")

person_class_ids = [
    class_id
    for class_id, name in model.names.items()
    if name.strip().lower() == "person"
]
if not person_class_ids:
    raise ValueError("The model vocabulary does not contain a person label.")

pose_model = YOLO("yolo11n-pose.pt")
phone_detection_class_id = next(
    (
        class_id
        for class_id, name in COCO_CLASSES.items()
        if name.strip().lower() == "cell phone"
    ),
    None,
)
if phone_detection_class_id is None:
    raise ValueError("RF-DETR's COCO classes do not include cell phone.")
phone_detector = RFDETRNano(
    resolution=640,
    device="cuda" if torch.cuda.is_available() else "cpu",
).inference(compile=False, batch_size=1)

capture_dir = Path(__file__).resolve().parent / "captured_phone_frames"
images_dir = capture_dir / "images"
labels_dir = capture_dir / "labels"
negative_images_dir = capture_dir / "negative_images"
negative_labels_dir = capture_dir / "negative_labels"
desk_zones_path = Path(__file__).resolve().parent / "desk_zones.json"
seat_report_dir = Path(__file__).resolve().parent / "seat_occupancy_data"
images_dir.mkdir(parents=True, exist_ok=True)
labels_dir.mkdir(parents=True, exist_ok=True)
negative_images_dir.mkdir(parents=True, exist_ok=True)
negative_labels_dir.mkdir(parents=True, exist_ok=True)
negative_frame_count = sum(1 for _ in negative_images_dir.glob("negative_*.jpg"))

camera = cv2.VideoCapture(camera_source, cv2.CAP_FFMPEG)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
if not camera.isOpened():
    raise RuntimeError(
        "Could not open the CCTV RTSP stream. Check the URL, credentials, "
        "network connection, and camera RTSP settings."
    )

running = True
camera_frame_lock = threading.Lock()
latest_camera_frame: np.ndarray | None = None
latest_camera_capture_monotonic: float | None = None
latest_camera_capture_time: datetime | None = None
camera_frame_sequence = 0
last_processed_camera_sequence = 0
negative_capture_interval_seconds = 1.0
last_negative_capture_time = 0.0
person_phone_use_seconds = {}
last_frame_time: float | None = None
last_report_capture_monotonic: float | None = None
last_report_capture_time: datetime | None = None
last_report_occupied_seats: set[str] = set()
MAX_REPORT_SAMPLE_GAP_SECONDS = 3.0
wrists_by_person_id: dict[int, list[tuple[float, float]]] = {}
phone_hand_history: dict[int, deque[bool]] = {}
pose_frame_counter = 0
cached_phone_detections: list[
    tuple[tuple[float, float, float, float], float]
] = []
phone_detection_generation = 0
last_processed_phone_generation = 0
phone_detections_lock = threading.Lock()
heatmap_scale = 4
person_heatmap: np.ndarray | None = None
heatmap_normalization_seconds = 120.0
phone_confidence_threshold = 0.15
phone_detector_confidence_threshold = 0.10
browser_host = "127.0.0.1"
browser_port = 8765
latest_frame_lock = threading.Lock()
latest_jpeg_frame: bytes | None = None
web_server: ThreadingHTTPServer | None = None


class SeatState(TypedDict):
    person_id: int | None
    seconds: float
    last_seen: float


desk_zones: list[DeskZone] = []
seat_states: dict[str, SeatState] = {}
chair_setup_mode = False
zone_draw_start: tuple[int, int, int, int] | None = None
zone_draw_rectangle_id: int | None = None
zone_edit_mode: str | None = None
zone_edit_name: str | None = None
zone_edit_initial_bounds: tuple[int, int, int, int] | None = None
display_geometry: tuple[int, int, int, int, int, int] | None = None
canvas_frame_item: int | None = None


class LiveCameraHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            page = (
                "<!doctype html><html><head><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width, initial-scale=1'>"
                "<title>CCTV live view</title><style>"
                "body{margin:0;background:#0b1020;color:#e5edf8;font:16px Arial}"
                "header{padding:16px 22px;background:#111a2b}"
                "main{height:calc(100vh - 60px);display:grid;place-items:center}"
                "img{max-width:100%;max-height:100%;object-fit:contain}"
                "</style></head><body><header>CCTV live camera</header>"
                "<main><img src='/stream.mjpg' alt='Live camera stream'></main>"
                "</body></html>"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            self.wfile.write(page)
            return

        if self.path != "/stream.mjpg":
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header(
            "Content-Type",
            "multipart/x-mixed-replace; boundary=frame",
        )
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.end_headers()
        while running:
            with latest_frame_lock:
                frame_bytes = latest_jpeg_frame
            if frame_bytes is None:
                time.sleep(0.05)
                continue
            try:
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                self.wfile.write(
                    f"Content-Length: {len(frame_bytes)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(frame_bytes + b"\r\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                break
            time.sleep(0.03)


def stop_camera():
    global running, web_server
    persist_seat_report(force=True)
    running = False
    if camera.isOpened():
        camera.release()
    if web_server is not None:
        web_server.shutdown()
        web_server.server_close()
        web_server = None
    window.destroy()


def capture_camera_frames():
    global latest_camera_frame, latest_camera_capture_monotonic
    global latest_camera_capture_time, camera_frame_sequence

    while running:
        success, frame = camera.read()
        if not success:
            time.sleep(0.05)
            continue
        captured_monotonic = time.monotonic()
        captured_at = datetime.now()
        with camera_frame_lock:
            latest_camera_frame = frame
            latest_camera_capture_monotonic = captured_monotonic
            latest_camera_capture_time = captured_at
            camera_frame_sequence += 1


def detect_phone_candidates():
    global cached_phone_detections, phone_detection_generation
    last_detection_sequence = 0

    while running:
        with camera_frame_lock:
            if (
                latest_camera_frame is None
                or camera_frame_sequence == last_detection_sequence
            ):
                frame = None
                sequence = last_detection_sequence
            else:
                frame = latest_camera_frame.copy()
                sequence = camera_frame_sequence

        if frame is None:
            time.sleep(0.01)
            continue

        detections = phone_detector.predict(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            threshold=phone_detector_confidence_threshold,
        )
        result = []
        if detections.class_id is not None:
            for class_id, confidence, bounds in zip(
                detections.class_id,
                detections.confidence,
                detections.xyxy,
            ):
                if int(class_id) != phone_detection_class_id:
                    continue
                phone_bounds = tuple(float(value) for value in bounds)
                result.append((phone_bounds, float(confidence)))

        with phone_detections_lock:
            cached_phone_detections = result
            phone_detection_generation += 1
        last_detection_sequence = sequence


def toggle_fullscreen(_=None):
    window.attributes("-fullscreen", not window.attributes("-fullscreen"))


def create_stat_card(parent, title, initial_value, value_color="#e5edf8"):
    card = tk.Frame(parent, bg="#172237", padx=14, pady=12)
    tk.Label(
        card,
        text=title,
        font=("Arial", 9, "bold"),
        bg="#172237",
        fg="#8da0bb",
    ).pack(anchor="w")
    value = tk.Label(
        card,
        text=initial_value,
        font=("Arial", 22, "bold"),
        bg="#172237",
        fg=value_color,
    )
    value.pack(anchor="w", pady=(4, 0))
    return card, value


def box_iou(
    first_box: tuple[float, float, float, float],
    second_box: tuple[float, float, float, float],
) -> float:
    x1 = max(first_box[0], second_box[0])
    y1 = max(first_box[1], second_box[1])
    x2 = min(first_box[2], second_box[2])
    y2 = min(first_box[3], second_box[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first_box[2] - first_box[0]) * max(
        0.0, first_box[3] - first_box[1]
    )
    second_area = max(0.0, second_box[2] - second_box[0]) * max(
        0.0, second_box[3] - second_box[1]
    )
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def distance_to_box(point: tuple[float, float], bounds: tuple[float, ...]) -> float:
    x, y = point
    dx = max(bounds[0] - x, 0.0, x - bounds[2])
    dy = max(bounds[1] - y, 0.0, y - bounds[3])
    return math.hypot(dx, dy)


def distance_to_mask(point: tuple[float, float], distance_map: np.ndarray) -> float:
    x, y = (int(round(value)) for value in point)
    if not (0 <= x < distance_map.shape[1] and 0 <= y < distance_map.shape[0]):
        return float("inf")
    return float(distance_map[y, x])


def draw_detection(
    frame: np.ndarray,
    bounds: tuple[float, float, float, float],
    label: str,
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = (int(value) for value in bounds)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text_size, baseline = cv2.getTextSize(
        label,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        2,
    )
    label_y = max(0, y1 - text_size[1] - baseline - 8)
    cv2.rectangle(
        frame,
        (x1, label_y),
        (x1 + text_size[0] + 8, label_y + text_size[1] + baseline + 6),
        color,
        thickness=-1,
    )
    cv2.putText(
        frame,
        label,
        (x1 + 4, label_y + text_size[1] + 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"
    return f"{minutes:02d}:{seconds_part:02d}"


def persist_seat_report(force: bool = False) -> None:
    global last_seat_report_save_time

    now = time.monotonic()
    if not force and now - last_seat_report_save_time < 60:
        return
    try:
        save_daily_report(daily_seat_report_path, daily_seat_report)
    except OSError as error:
        last_seat_report_save_time = now
        messagebox.showerror(
            "Could not save seat report data",
            f"Could not write {daily_seat_report_path}: {error}",
            parent=window,
        )
        return
    last_seat_report_save_time = now


def export_seat_report() -> None:
    seat_names = [zone["name"] for zone in desk_zones]
    destination = filedialog.asksaveasfilename(
        parent=window,
        title="Download seat occupancy report",
        initialfile=f"seat_occupancy_{daily_seat_report['date']}.csv",
        defaultextension=".csv",
        filetypes=[("CSV files", "*.csv")],
    )
    if not destination:
        return

    try:
        write_daily_report_csv(
            Path(destination),
            daily_seat_report,
            seat_names,
        )
    except OSError as error:
        messagebox.showerror(
            "Could not export seat report",
            f"Could not write the CSV file: {error}",
            parent=window,
        )


def apply_person_heatmap(
    frame: np.ndarray,
    heatmap_values: np.ndarray,
) -> np.ndarray:
    frame_height, frame_width = frame.shape[:2]
    blurred = cv2.GaussianBlur(heatmap_values, (0, 0), sigmaX=4)
    intensity = cv2.resize(
        np.clip(
            np.log1p(blurred) / math.log1p(heatmap_normalization_seconds),
            0.0,
            1.0,
        ),
        (frame_width, frame_height),
        interpolation=cv2.INTER_LINEAR,
    )

    heatmap = np.zeros_like(frame)
    heatmap[:, :, 1] = (intensity * 135).astype(np.uint8)
    heatmap[:, :, 2] = (intensity * 255).astype(np.uint8)
    return cv2.addWeighted(frame, 0.76, heatmap, 0.72, 0)


desk_zones = load_desk_zones(desk_zones_path)
seat_states = {
    zone["name"]: {"person_id": None, "seconds": 0.0, "last_seen": 0.0}
    for zone in desk_zones
}
daily_seat_report_path = seat_report_dir / f"{date.today().isoformat()}.json"
daily_seat_report = load_daily_report(
    daily_seat_report_path,
    date.today(),
    [zone["name"] for zone in desk_zones],
)
last_seat_report_save_time = time.monotonic()

BG = "#0b1020"
PANEL = "#111a2b"
TEXT = "#e5edf8"
MUTED = "#8da0bb"
GREEN = "#34d399"
BLUE = "#60a5fa"

window = tk.Tk()
window.title("CCTV Activity Monitor")
window.configure(bg=BG)
window.attributes("-fullscreen", True)
window.minsize(960, 620)


def toggle_chair_setup() -> None:
    global chair_setup_mode

    chair_setup_mode = not chair_setup_mode
    reset_zone_drag_state()
    if chair_setup_mode:
        chair_setup_button.configure(text="FINISH CHAIR SETUP")
        video_canvas.itemconfigure(setup_hint_background, state="normal")
        video_canvas.itemconfigure(setup_hint_text, state="normal")
        video_canvas.tag_raise("setup-hint")
        chair_setup_status_label.configure(
            text="Drag a chair to move it, drag a corner to resize, "
            "or drag empty space to add one."
        )
    else:
        chair_setup_button.configure(text="SET CHAIR AREAS")
        video_canvas.itemconfigure(setup_hint_background, state="hidden")
        video_canvas.itemconfigure(setup_hint_text, state="hidden")
        chair_setup_status_label.configure(
            text=(
                f"Saved {len(desk_zones)} chair area(s)."
                if desk_zones
                else "No chair areas configured. Select SET CHAIR AREAS to begin."
            )
        )


def point_from_display_event(event: tk.Event) -> tuple[int, int, int, int] | None:
    if display_geometry is None:
        return None
    offset_x, offset_y, shown_width, shown_height, frame_width, frame_height = (
        display_geometry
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


def canvas_bounds_from_frame(
    bounds: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> tuple[float, float, float, float]:
    if display_geometry is None:
        raise RuntimeError("The camera display geometry is unavailable.")
    offset_x, offset_y, shown_width, shown_height, _, _ = display_geometry
    x1, y1, x2, y2 = bounds
    return (
        offset_x + x1 * shown_width / frame_width,
        offset_y + y1 * shown_height / frame_height,
        offset_x + x2 * shown_width / frame_width,
        offset_y + y2 * shown_height / frame_height,
    )


def find_zone_drag_target(
    point: tuple[int, int, int, int],
) -> tuple[DeskZone, str] | None:
    x, y, frame_width, frame_height = point
    if display_geometry is None:
        return None
    _, _, shown_width, shown_height, _, _ = display_geometry
    tolerance_x = max(8, int(12 * frame_width / shown_width))
    tolerance_y = max(8, int(12 * frame_height / shown_height))

    for zone in reversed(desk_zones):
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


def zone_drag_bounds(
    point: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    if zone_draw_start is None:
        raise RuntimeError("No chair-area drag is active.")
    start_x, start_y, frame_width, frame_height = zone_draw_start
    x, y, current_width, current_height = point
    if (frame_width, frame_height) != (current_width, current_height):
        raise ValueError("Camera size changed during chair-area editing.")

    if zone_edit_initial_bounds is not None:
        if zone_edit_mode == "move":
            return move_bounds(
                zone_edit_initial_bounds,
                x - start_x,
                y - start_y,
                frame_width,
                frame_height,
            )
        if zone_edit_mode in {"nw", "ne", "sw", "se"}:
            return resize_bounds(
                zone_edit_initial_bounds,
                zone_edit_mode,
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


def reset_zone_drag_state() -> None:
    global zone_draw_start, zone_draw_rectangle_id
    global zone_edit_mode, zone_edit_name, zone_edit_initial_bounds

    zone_draw_start = None
    zone_edit_mode = None
    zone_edit_name = None
    zone_edit_initial_bounds = None
    if zone_draw_rectangle_id is not None:
        video_canvas.delete(zone_draw_rectangle_id)
        zone_draw_rectangle_id = None


def begin_zone_draw(event: tk.Event) -> None:
    global zone_draw_start, zone_draw_rectangle_id
    global zone_edit_mode, zone_edit_name, zone_edit_initial_bounds

    if not chair_setup_mode:
        return
    point = point_from_display_event(event)
    if point is None:
        return
    zone_draw_start = point
    zone_edit_mode = "draw"
    zone_edit_name = None
    zone_edit_initial_bounds = None
    selected_zone = find_zone_drag_target(point)
    if selected_zone is not None:
        zone, zone_edit_mode = selected_zone
        zone_edit_name = zone["name"]
        zone_edit_initial_bounds = zone_pixel_bounds(zone, point[2], point[3])
    if zone_draw_rectangle_id is not None:
        video_canvas.delete(zone_draw_rectangle_id)
    initial_bounds = zone_edit_initial_bounds or (
        point[0],
        point[1],
        point[0],
        point[1],
    )
    zone_draw_rectangle_id = video_canvas.create_rectangle(
        *canvas_bounds_from_frame(initial_bounds, point[2], point[3]),
        outline="#ffd166",
        width=3,
        dash=(6, 3),
        tags=("chair-zone-draft",),
    )


def update_zone_draw(event: tk.Event) -> None:
    if (
        not chair_setup_mode
        or zone_draw_start is None
        or zone_draw_rectangle_id is None
    ):
        return
    point = point_from_display_event(event)
    if point is not None:
        try:
            bounds = zone_drag_bounds(point)
        except ValueError:
            return
        video_canvas.coords(
            zone_draw_rectangle_id,
            *canvas_bounds_from_frame(bounds, point[2], point[3]),
        )


def finish_zone_draw(event: tk.Event) -> None:
    global desk_zones, seat_states
    global last_report_capture_monotonic, last_report_capture_time
    global last_report_occupied_seats

    if not chair_setup_mode or zone_draw_start is None:
        return
    point = point_from_display_event(event)
    start = zone_draw_start
    if point is None:
        reset_zone_drag_state()
        return
    start_x, start_y, start_width, start_height = start
    _, _, frame_width, frame_height = point
    if (start_width, start_height) != (frame_width, frame_height):
        reset_zone_drag_state()
        chair_setup_status_label.configure(
            text="Camera size changed. Start the chair adjustment again."
        )
        return
    try:
        bounds = zone_drag_bounds(point)
    except ValueError:
        reset_zone_drag_state()
        chair_setup_status_label.configure(
            text="Camera size changed. Start the chair adjustment again."
        )
        return
    edit_name = zone_edit_name
    is_edit = zone_edit_initial_bounds is not None
    reset_zone_drag_state()
    x1, y1, x2, y2 = bounds
    if not is_edit and (x2 - x1 < 10 or y2 - y1 < 10):
        chair_setup_status_label.configure(
            text="Area too small. Drag a larger box around the seated area."
        )
        return
    if is_edit:
        if edit_name is None:
            raise RuntimeError("Edited chair area is missing its name.")
        name = edit_name
    else:
        answer = simpledialog.askstring(
            "Name this chair area",
            "Enter a short seat name (for example, Desk 1):",
            parent=window,
        )
        if answer is None:
            return
        name = answer.strip()
        if not name:
            chair_setup_status_label.configure(text="Seat name cannot be empty.")
            return
        existing = next(
            (
                zone
                for zone in desk_zones
                if zone["name"].casefold() == name.casefold()
            ),
            None,
        )
        if existing is not None:
            name = existing["name"]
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
        zone for zone in desk_zones if zone["name"].casefold() != name.casefold()
    ]
    updated_zones.append(new_zone)
    try:
        save_desk_zones(desk_zones_path, updated_zones)
    except OSError as error:
        messagebox.showerror(
            "Could not save chair area",
            f"Could not write {desk_zones_path}: {error}",
            parent=window,
        )
        return

    desk_zones = updated_zones
    seat_states.setdefault(name, {"person_id": None, "seconds": 0.0, "last_seen": 0.0})
    last_report_capture_monotonic = None
    last_report_capture_time = None
    last_report_occupied_seats = set()
    chair_setup_status_label.configure(
        text=(
            f"Adjusted '{name}'."
            if is_edit
            else f"Saved '{name}'. Draw another area or finish setup."
        )
    )


def refresh_seat_summary() -> None:
    occupied_count = sum(
        seat_states[zone["name"]]["person_id"] is not None
        for zone in desk_zones
    )
    chair_count_label.configure(
        text=f"{occupied_count} of {len(desk_zones)} chair areas occupied"
    )
    report_summary = summarize_daily_report(
        daily_seat_report,
        [zone["name"] for zone in desk_zones],
    )
    seat_report_summary_label.configure(
        text=(
            f"{REPORT_WINDOW_LABEL} average: "
            f"{report_summary['average_occupied_seats']:.2f} of {len(desk_zones)} "
            f"| total seat time: "
            f"{format_duration(report_summary['total_occupied_seconds'])} "
            f"| monitored: {format_duration(report_summary['monitored_seconds'])} "
            f"({report_summary['window_coverage_percent']:.1f}% of full window recorded) "
            f"| long gaps excluded: {daily_seat_report['skipped_gaps']}"
        )
    )
    if not desk_zones:
        seat_occupancy_label.configure(text="No chair areas configured.")
        return
    lines = []
    for zone in desk_zones:
        state = seat_states[zone["name"]]
        report_seconds = daily_seat_report["seats"].get(zone["name"], 0.0)
        if state["person_id"] is None:
            lines.append(
                f"{zone['name']}: EMPTY  |  today {format_duration(report_seconds)}"
            )
        else:
            lines.append(
                f"{zone['name']}: {format_duration(state['seconds'])}  |  OCCUPIED"
                f"  |  today {format_duration(report_seconds)}"
            )
    seat_occupancy_label.configure(text="\n".join(lines))


def update_seat_occupancy(
    people: list[tuple[int, tuple[float, float, float, float]]],
    elapsed: float,
    now: float,
    frame_width: int,
    frame_height: int,
) -> dict[int, str]:
    candidates_by_zone: dict[str, list[tuple[float, int]]] = {
        zone["name"]: [] for zone in desk_zones
    }
    for person_id, person_bounds in people:
        center_x = (person_bounds[0] + person_bounds[2]) / 2
        center_y = (person_bounds[1] + person_bounds[3]) / 2
        matching_zones = []
        for zone in desk_zones:
            x1, y1, x2, y2 = zone_pixel_bounds(zone, frame_width, frame_height)
            if x1 <= center_x <= x2 and y1 <= center_y <= y2:
                zone_center_x = (x1 + x2) / 2
                zone_center_y = (y1 + y2) / 2
                zone_width = max(1, x2 - x1)
                zone_height = max(1, y2 - y1)
                distance = math.hypot(
                    (center_x - zone_center_x) / zone_width,
                    (center_y - zone_center_y) / zone_height,
                )
                matching_zones.append((distance, zone["name"]))
        if matching_zones:
            distance, best_zone_name = min(matching_zones)
            candidates_by_zone[best_zone_name].append((distance, person_id))

    person_to_seat: dict[int, str] = {}
    for zone in desk_zones:
        name = zone["name"]
        state = seat_states[name]
        candidates = candidates_by_zone[name]
        if candidates:
            _, person_id = min(candidates)
            if state["person_id"] != person_id:
                state["seconds"] = 0.0
            state["person_id"] = person_id
            state["seconds"] += elapsed
            state["last_seen"] = now
            person_to_seat[person_id] = name
        elif state["person_id"] is not None:
            if now - state["last_seen"] <= 2.0:
                state["seconds"] += elapsed
            else:
                state["person_id"] = None
                state["seconds"] = 0.0
                state["last_seen"] = 0.0
    return person_to_seat


def draw_chair_zones(
    frame: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> None:
    for zone in desk_zones:
        x1, y1, x2, y2 = zone_pixel_bounds(zone, frame_width, frame_height)
        state = seat_states[zone["name"]]
        occupied = state["person_id"] is not None
        color = (70, 190, 120) if occupied else (130, 150, 180)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = (
            f"{zone['name']} {format_duration(state['seconds'])}"
            if occupied
            else f"{zone['name']} EMPTY"
        )
        cv2.putText(
            frame,
            label,
            (x1 + 4, min(frame_height - 6, y1 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
        if chair_setup_mode:
            for corner_x, corner_y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
                handle_x = min(max(corner_x, 0), frame_width - 1)
                handle_y = min(max(corner_y, 0), frame_height - 1)
                cv2.circle(
                    frame,
                    (handle_x, handle_y),
                    6,
                    (0, 209, 255),
                    thickness=-1,
                )


main_frame = tk.Frame(window, bg=BG)
main_frame.pack(fill="both", expand=True, padx=22, pady=16)

top_bar = tk.Frame(main_frame, bg=BG)
top_bar.pack(fill="x", pady=(0, 16))

heading = tk.Frame(top_bar, bg=BG)
heading.pack(side="left")
tk.Label(
    heading,
    text="CCTV ACTIVITY MONITOR",
    font=("Arial", 18, "bold"),
    bg=BG,
    fg=TEXT,
).pack(anchor="w")
tk.Label(
    heading,
    text="Phone activity, desk-chair occupancy, and people density",
    font=("Arial", 10),
    bg=BG,
    fg=MUTED,
).pack(anchor="w", pady=(3, 0))

toolbar = tk.Frame(top_bar, bg=BG)
toolbar.pack(side="right")
show_heatmap_var = tk.BooleanVar(value=True)
tk.Label(
    toolbar,
    text="●  LIVE STREAM",
    font=("Arial", 10, "bold"),
    bg=BG,
    fg=GREEN,
).pack(side="left", padx=(0, 18))
tk.Checkbutton(
    toolbar,
    text="SHOW HEATMAP",
    variable=show_heatmap_var,
    font=("Arial", 9, "bold"),
    bg=BG,
    fg=TEXT,
    activebackground=BG,
    activeforeground=TEXT,
    selectcolor="#172237",
    relief="flat",
    highlightthickness=0,
    cursor="hand2",
).pack(side="left", padx=(0, 16))
stop_button = tk.Button(
    toolbar,
    text="STOP CAMERA",
    command=stop_camera,
    font=("Arial", 10, "bold"),
    bg="#b9384d",
    fg="white",
    activebackground="#d14a60",
    activeforeground="white",
    relief="flat",
    padx=16,
    pady=9,
    cursor="hand2",
)
chair_setup_button = tk.Button(
    toolbar,
    text="SET CHAIR AREAS",
    command=toggle_chair_setup,
    font=("Arial", 10, "bold"),
    bg="#2266a8",
    fg="white",
    activebackground="#347fc4",
    activeforeground="white",
    relief="flat",
    padx=14,
    pady=9,
    cursor="hand2",
)
chair_setup_button.pack(side="left", padx=(0, 10))
stop_button.pack(side="left")

content = tk.Frame(main_frame, bg=BG)
content.pack(fill="both", expand=True)
content.grid_rowconfigure(0, weight=1)
content.grid_columnconfigure(0, weight=1)

video_card = tk.Frame(
    content,
    bg=PANEL,
    highlightthickness=1,
    highlightbackground="#26354d",
)
video_card.grid(row=0, column=0, sticky="nsew", padx=(0, 16))
video_card.grid_rowconfigure(1, weight=1)
video_card.grid_columnconfigure(0, weight=1)

video_header = tk.Frame(video_card, bg=PANEL)
video_header.grid(row=0, column=0, sticky="ew", padx=16, pady=13)
tk.Label(
    video_header,
    text="LIVE CAMERA FEED + DENSITY HEATMAP",
    font=("Arial", 10, "bold"),
    bg=PANEL,
    fg=TEXT,
).pack(side="left")
tk.Label(
    video_header,
    text="AMBER HOTSPOTS: MORE PEOPLE",
    font=("Arial", 9),
    bg=PANEL,
    fg="#ffb454",
).pack(side="right")

video_stage = tk.Frame(video_card, bg="#050912")
video_stage.grid(row=1, column=0, sticky="nsew", padx=12, pady=(0, 12))
video_canvas = tk.Canvas(
    video_stage,
    bg="#050912",
    highlightthickness=0,
    cursor="crosshair",
)
video_canvas.pack(fill="both", expand=True)
setup_hint_background = video_canvas.create_rectangle(
    14,
    14,
    620,
    52,
    fill="#111a2b",
    outline="#ffd166",
    width=1,
    state="hidden",
    tags=("setup-hint",),
)
setup_hint_text = video_canvas.create_text(
    24,
    33,
    anchor="w",
    text="EDIT MODE  |  Drag chair to move; drag corner to resize; empty space to add",
    fill="#ffd166",
    font=("Arial", 10, "bold"),
    state="hidden",
    tags=("setup-hint",),
)
video_canvas.bind("<ButtonPress-1>", begin_zone_draw)
video_canvas.bind("<B1-Motion>", update_zone_draw)
video_canvas.bind("<ButtonRelease-1>", finish_zone_draw)

side_panel = tk.Frame(content, bg=BG, width=350)
side_panel.grid(row=0, column=1, sticky="ns")
side_panel.grid_propagate(False)
side_panel.grid_rowconfigure(3, weight=1)
side_panel.grid_columnconfigure(0, weight=1)

tk.Label(
    side_panel,
    text="LIVE SUMMARY",
    font=("Arial", 11, "bold"),
    bg=BG,
    fg=TEXT,
).grid(row=0, column=0, sticky="w", pady=(0, 10))

stats = tk.Frame(side_panel, bg=BG)
stats.grid(row=1, column=0, sticky="ew", pady=(0, 14))
stats.grid_columnconfigure(0, weight=1, uniform="stats")
stats.grid_columnconfigure(1, weight=1, uniform="stats")
people_card, people_count_value = create_stat_card(stats, "PEOPLE IN VIEW", "0")
people_card.grid(row=0, column=0, sticky="ew", padx=(0, 6))
phone_card, phone_count_value = create_stat_card(
    stats, "PHONES IN HAND", "0", "#ffb454"
)
phone_card.grid(row=0, column=1, sticky="ew", padx=(6, 0))
total_use_card, total_use_value = create_stat_card(stats, "TOTAL USE", "0.00 min")
total_use_card.grid(row=1, column=0, sticky="ew", padx=(0, 6), pady=(8, 0))
heatmap_card, heatmap_window_value = create_stat_card(
    stats, "HEATMAP WINDOW", "15 min", "#ffb454"
)
heatmap_card.grid(row=1, column=1, sticky="ew", padx=(6, 0), pady=(8, 0))
negative_card, negative_count_value = create_stat_card(
    stats, "NEGATIVE FRAMES", str(negative_frame_count), MUTED
)
negative_card.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
activity_card = tk.Frame(
    side_panel,
    bg=PANEL,
    highlightthickness=1,
    highlightbackground="#26354d",
    padx=16,
    pady=16,
)
activity_card.grid(row=2, column=0, sticky="nsew")
tk.Label(
    activity_card,
    text="PHONE-IN-HAND STATUS",
    font=("Arial", 9, "bold"),
    bg=PANEL,
    fg=MUTED,
).pack(anchor="w")
activity_status_label = tk.Label(
    activity_card,
    text="Waiting for camera detections",
    font=("Arial", 15, "bold"),
    bg=PANEL,
    fg=TEXT,
    wraplength=300,
    justify="left",
)
activity_status_label.pack(anchor="w", pady=(12, 8))
activity_detail_label = tk.Label(
    activity_card,
    text="Only anonymous detection counts are shown.",
    font=("Arial", 10),
    bg=PANEL,
    fg=MUTED,
    wraplength=300,
    justify="left",
)
activity_detail_label.pack(anchor="w")

seat_card = tk.Frame(
    side_panel,
    bg=PANEL,
    highlightthickness=1,
    highlightbackground="#26354d",
    padx=16,
    pady=12,
)
seat_card.grid(row=3, column=0, sticky="nsew", pady=(12, 0))
tk.Label(
    seat_card,
    text="DESK / CHAIR OCCUPANCY",
    font=("Arial", 9, "bold"),
    bg=PANEL,
    fg=MUTED,
).pack(anchor="w")
chair_setup_status_label = tk.Label(
    seat_card,
    text=(
        f"Saved chair areas use anonymous tracking. Daily reports cover "
        f"{REPORT_WINDOW_LABEL} while monitoring is running; gaps over "
        f"{MAX_REPORT_SAMPLE_GAP_SECONDS:g} seconds are excluded."
        if desk_zones
        else "No chair areas configured. Select SET CHAIR AREAS to begin."
    ),
    font=("Arial", 9),
    bg=PANEL,
    fg=TEXT,
    wraplength=300,
    justify="left",
)
chair_setup_status_label.pack(anchor="w", pady=(6, 8))
chair_count_label = tk.Label(
    seat_card,
    text=f"0 of {len(desk_zones)} chair areas occupied",
    font=("Arial", 9, "bold"),
    bg=PANEL,
    fg=GREEN,
)
chair_count_label.pack(anchor="w", pady=(0, 6))
seat_report_summary_label = tk.Label(
    seat_card,
    text=f"{REPORT_WINDOW_LABEL} average occupied seats: 0",
    font=("Arial", 9),
    bg=PANEL,
    fg=BLUE,
    wraplength=300,
    justify="left",
)
seat_report_summary_label.pack(anchor="w", pady=(0, 8))
tk.Button(
    seat_card,
    text="DOWNLOAD CSV REPORT",
    command=export_seat_report,
    font=("Arial", 9, "bold"),
    bg="#2266a8",
    fg="white",
    activebackground="#347fc4",
    activeforeground="white",
    relief="flat",
    padx=12,
    pady=7,
    cursor="hand2",
).pack(anchor="w", pady=(0, 8))
seat_occupancy_label = tk.Label(
    seat_card,
    text="No chair areas configured.",
    font=("Arial", 10, "bold"),
    bg=PANEL,
    fg=TEXT,
    wraplength=300,
    justify="left",
)
seat_occupancy_label.pack(anchor="w")

method_card = tk.Frame(side_panel, bg="#172237", padx=12, pady=10)
method_card.grid(row=4, column=0, sticky="ew", pady=(12, 0))
tk.Label(
    method_card,
    text="RF-DETR + YOLOE + POSE",
    font=("Arial", 9, "bold"),
    bg="#172237",
    fg=BLUE,
).pack(anchor="w")
tk.Label(
    method_card,
    text=(
        "RF-DETR proposes phone boxes; shape and wrist checks reject desk objects. "
        "Only phones confirmed in 2 of 3 checks are highlighted. Chair timers track "
        "anonymous person detections inside the areas you draw."
    ),
    font=("Arial", 9),
    bg="#172237",
    fg=MUTED,
    wraplength=310,
    justify="left",
).pack(anchor="w", pady=(5, 0))

footer = tk.Frame(main_frame, bg=BG)
footer.pack(fill="x", pady=(12, 0))
tk.Label(
    footer,
    text=f"Browser live view: http://{browser_host}:{browser_port}/",
    font=("Arial", 9),
    bg=BG,
    fg=MUTED,
).pack(side="left")
tk.Label(
    footer,
    text=f"Training captures: {capture_dir.name}/",
    font=("Arial", 9),
    bg=BG,
    fg=MUTED,
).pack(side="left", padx=(18, 0))
tk.Label(
    footer,
    text="ESC  Exit fullscreen     F11  Toggle fullscreen",
    font=("Arial", 9),
    bg=BG,
    fg=MUTED,
).pack(side="right")

window.bind("<Escape>", lambda _: window.attributes("-fullscreen", False))
window.bind("<F11>", toggle_fullscreen)


def update_frame():
    global last_negative_capture_time, last_frame_time, negative_frame_count
    global wrists_by_person_id, pose_frame_counter, person_heatmap
    global last_processed_camera_sequence
    global last_processed_phone_generation
    global latest_jpeg_frame
    global display_geometry
    global canvas_frame_item
    global daily_seat_report, daily_seat_report_path
    global last_report_capture_monotonic, last_report_capture_time
    global last_report_occupied_seats

    if not running:
        return

    frame_capture_monotonic = None
    frame_captured_at = None
    with camera_frame_lock:
        if (
            latest_camera_frame is None
            or camera_frame_sequence == last_processed_camera_sequence
        ):
            frame = None
        else:
            frame = latest_camera_frame.copy()
            frame_capture_monotonic = latest_camera_capture_monotonic
            frame_captured_at = latest_camera_capture_time
            last_processed_camera_sequence = camera_frame_sequence
    if frame is None:
        window.after(10, update_frame)
        return
    if frame_capture_monotonic is None or frame_captured_at is None:
        raise RuntimeError("The camera frame is missing its capture timestamp.")

    results = model.track(
        frame,
        persist=True,
        verbose=False,
        classes=sorted(set(phone_class_ids + person_class_ids)),
        conf=phone_confidence_threshold,
        tracker="botsort.yaml",
    )[0]

    boxes = results.boxes
    people = []
    phones = []
    frame_height, frame_width = frame.shape[:2]
    if boxes is not None:
        masks = results.masks
        for box_index, box in enumerate(boxes):
            class_id = int(box.cls[0])
            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            if class_id in person_class_ids:
                if box.id is not None:
                    people.append((int(box.id[0]), (x1, y1, x2, y2)))
            elif class_id in phone_class_ids:
                confidence = float(box.conf[0])
                if confidence < phone_confidence_threshold:
                    continue

                phone_bounds = (x1, y1, x2, y2)
                distance_map = None
                if masks is not None:
                    phone_mask = masks.data[box_index].cpu().numpy()
                    if phone_mask.shape != frame.shape[:2]:
                        phone_mask = cv2.resize(
                            phone_mask,
                            (frame_width, frame_height),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    if np.any(phone_mask > 0.5):
                        background_mask = (phone_mask <= 0.5).astype(np.uint8)
                        distance_map = cv2.distanceTransform(
                            background_mask,
                            cv2.DIST_L2,
                            3,
                        )
                phones.append((phone_bounds, confidence, distance_map))

    has_fresh_yoloe_phone = bool(phones)
    with phone_detections_lock:
        phone_candidates = cached_phone_detections.copy()
        phone_generation = phone_detection_generation
    has_new_phone_result = phone_generation != last_processed_phone_generation
    for phone_bounds, confidence in phone_candidates:
        duplicate_index = next(
            (
                index
                for index, (existing_bounds, _, _) in enumerate(phones)
                if box_iou(phone_bounds, existing_bounds) >= 0.5
            ),
            None,
        )
        if duplicate_index is not None:
            existing_bounds, existing_confidence, distance_map = phones[duplicate_index]
            if confidence > existing_confidence:
                phones[duplicate_index] = (
                    existing_bounds,
                    confidence,
                    distance_map,
                )
            continue
        phones.append((phone_bounds, confidence, None))

    current_person_ids = {person_id for person_id, _ in people}
    pose_frame_counter += 1
    if current_person_ids and pose_frame_counter % 3 == 0:
        pose_result = pose_model.predict(frame, classes=[0], verbose=False)[0]
        wrist_updates = {}
        if pose_result.boxes is not None and pose_result.keypoints is not None:
            for pose_index, pose_box in enumerate(pose_result.boxes):
                pose_coordinates = pose_box.xyxy[0].tolist()
                pose_bounds = (
                    float(pose_coordinates[0]),
                    float(pose_coordinates[1]),
                    float(pose_coordinates[2]),
                    float(pose_coordinates[3]),
                )
                best_person_id = None
                best_iou = 0.0
                for person_id, person_bounds in people:
                    overlap = box_iou(pose_bounds, person_bounds)
                    if overlap > best_iou:
                        best_person_id = person_id
                        best_iou = overlap
                if best_person_id is not None and best_iou >= 0.25:
                    keypoints = pose_result.keypoints.data[pose_index].cpu().numpy()
                    wrist_updates[best_person_id] = [
                        (float(keypoints[index][0]), float(keypoints[index][1]))
                        for index in (9, 10)
                        if keypoints[index][2] >= 0.25
                    ]
        wrists_by_person_id = {
            person_id: wrist_updates.get(person_id, [])
            for person_id in current_person_ids
        }
    elif not current_person_ids:
        wrists_by_person_id = {}
    else:
        wrists_by_person_id = {
            person_id: wrists_by_person_id.get(person_id, [])
            for person_id in current_person_ids
        }

    instant_phone_matches = {}
    instant_active_person_ids = set()
    for phone_index, (phone_bounds, confidence, distance_map) in enumerate(phones):
        phone_width = phone_bounds[2] - phone_bounds[0]
        phone_height = phone_bounds[3] - phone_bounds[1]
        shorter_side = min(phone_width, phone_height)
        if shorter_side <= 0:
            continue
        phone_aspect_ratio = max(phone_width, phone_height) / shorter_side
        phone_shaped = phone_aspect_ratio >= 1.2
        phone_diagonal = math.hypot(phone_width, phone_height)

        best_person_id = None
        best_distance = float("inf")
        for person_id, person_bounds in people:
            person_height = person_bounds[3] - person_bounds[1]
            max_hand_distance = max(
                phone_diagonal * 0.3,
                person_height * 0.06,
                8.0,
            )
            if not phone_shaped:
                if confidence < 0.20:
                    continue
                max_hand_distance = min(max_hand_distance, max(phone_diagonal * 0.15, 6.0))
            for wrist in wrists_by_person_id.get(person_id, []):
                distance = (
                    distance_to_mask(wrist, distance_map)
                    if distance_map is not None
                    else distance_to_box(wrist, phone_bounds)
                )
                if distance <= max_hand_distance and distance < best_distance:
                    best_person_id = person_id
                    best_distance = distance
        if best_person_id is not None:
            instant_phone_matches[phone_index] = best_person_id
            instant_active_person_ids.add(best_person_id)

    for stale_person_id in phone_hand_history.keys() - current_person_ids:
        del phone_hand_history[stale_person_id]
    if has_new_phone_result or has_fresh_yoloe_phone:
        for person_id in current_person_ids:
            history = phone_hand_history.setdefault(person_id, deque(maxlen=3))
            history.append(person_id in instant_active_person_ids)
        last_processed_phone_generation = phone_generation
    active_person_ids = {
        person_id
        for person_id, history in phone_hand_history.items()
        if len(history) >= 2 and sum(history) >= 2
    }
    phones_in_hand = {
        phone_index
        for phone_index, person_id in instant_phone_matches.items()
        if person_id in active_person_ids
    }
    label_lines = []
    for phone_index in sorted(phones_in_hand):
        x1, y1, x2, y2 = phones[phone_index][0]
        x_center = ((x1 + x2) / 2) / frame_width
        y_center = ((y1 + y2) / 2) / frame_height
        box_width = (x2 - x1) / frame_width
        box_height = (y2 - y1) / frame_height
        label_lines.append(
            f"0 {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

    now = time.monotonic()
    elapsed_since_frame = (
        0.0 if last_frame_time is None else max(0.0, now - last_frame_time)
    )
    elapsed = min(elapsed_since_frame, 1.0)
    seat_elapsed = min(elapsed_since_frame, 3.0)
    last_frame_time = now
    report_now = frame_captured_at
    if report_now.date().isoformat() != daily_seat_report["date"]:
        persist_seat_report(force=True)
        daily_seat_report_path = (
            seat_report_dir / f"{report_now.date().isoformat()}.json"
        )
        daily_seat_report = load_daily_report(
            daily_seat_report_path,
            report_now.date(),
            [zone["name"] for zone in desk_zones],
        )
        last_report_capture_monotonic = None
        last_report_capture_time = None
        last_report_occupied_seats = set()
    frame_height, frame_width = frame.shape[:2]
    heatmap_shape = (
        max(1, (frame_height + heatmap_scale - 1) // heatmap_scale),
        max(1, (frame_width + heatmap_scale - 1) // heatmap_scale),
    )
    if person_heatmap is None or person_heatmap.shape != heatmap_shape:
        person_heatmap = np.zeros(heatmap_shape, dtype=np.float32)
    decay = math.exp(-elapsed / 900.0)
    person_heatmap *= decay
    for person_id, _ in people:
        person_phone_use_seconds.setdefault(person_id, 0.0)
        if person_id in active_person_ids:
            person_phone_use_seconds[person_id] += elapsed
    person_to_seat = update_seat_occupancy(
        people,
        seat_elapsed,
        now,
        frame_width,
        frame_height,
    )
    current_occupied_seats = {
        zone["name"]
        for zone in desk_zones
        if seat_states[zone["name"]]["person_id"] is not None
    }
    if desk_zones:
        add_sampled_interval(
            daily_seat_report,
            last_report_capture_time,
            report_now,
            last_report_occupied_seats,
            (
                frame_capture_monotonic - last_report_capture_monotonic
                if last_report_capture_monotonic is not None
                else None
            ),
            MAX_REPORT_SAMPLE_GAP_SECONDS,
        )
    last_report_capture_monotonic = frame_capture_monotonic
    last_report_capture_time = report_now
    last_report_occupied_seats = current_occupied_seats
    refresh_seat_summary()
    persist_seat_report()
    if elapsed > 0:
        for _, person_bounds in people:
            x1, _, x2, y2 = person_bounds
            center = (
                int(((x1 + x2) / 2) / heatmap_scale),
                int(y2 / heatmap_scale),
            )
            cv2.circle(person_heatmap, center, 10, float(elapsed), thickness=-1)

    people_count_value.configure(text=str(len(people)))
    phone_count_value.configure(text=str(len(phones_in_hand)))
    total_use_minutes = sum(person_phone_use_seconds.values()) / 60
    total_use_value.configure(text=f"{total_use_minutes:.2f} min")
    if phones_in_hand:
        activity_status_label.configure(
            text=f"{len(phones_in_hand)} phone(s) detected in hand",
            fg="#ffb454",
        )
    elif instant_phone_matches:
        activity_status_label.configure(
            text="Phone candidate near wrist; confirming",
            fg="#ffb454",
        )
    elif people:
        activity_status_label.configure(
            text="People detected; no phone near a wrist",
            fg=TEXT,
        )
    else:
        activity_status_label.configure(text="No people in view", fg=TEXT)
    activity_detail_label.configure(
        text=(
            f"{len(people)} people  |  {len(phones)} phone candidates  |  "
            f"{len(phones_in_hand)} confirmed in hand"
        )
    )

    if label_lines:
        filename = datetime.now().strftime("phone_%Y%m%d_%H%M%S_%f")
        image_path = images_dir / f"{filename}.jpg"
        label_path = labels_dir / f"{filename}.txt"
        if not cv2.imwrite(str(image_path), frame):
            raise OSError(f"Could not save training image to {image_path}")
        label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    else:
        now = time.monotonic()
        if now - last_negative_capture_time >= negative_capture_interval_seconds:
            filename = datetime.now().strftime("negative_%Y%m%d_%H%M%S_%f")
            image_path = negative_images_dir / f"{filename}.jpg"
            label_path = negative_labels_dir / f"{filename}.txt"
            if not cv2.imwrite(str(image_path), frame):
                raise OSError(f"Could not save negative training image to {image_path}")
            label_path.write_text("", encoding="utf-8")
            last_negative_capture_time = now
            negative_frame_count += 1
            negative_count_value.configure(text=str(negative_frame_count))

    annotated = frame.copy()
    for person_id, person_bounds in people:
        seat_name = person_to_seat.get(person_id)
        if seat_name is None:
            continue
        label = (
            f"{seat_name} "
            f"{format_duration(seat_states[seat_name]['seconds'])}"
        )
        draw_detection(annotated, person_bounds, label, (70, 190, 120))
    for phone_index in sorted(phones_in_hand):
        if instant_phone_matches.get(phone_index) not in person_to_seat:
            continue
        phone_bounds, confidence, _ = phones[phone_index]
        draw_detection(
            annotated,
            phone_bounds,
            f"PHONE IN HAND {confidence:.2f}",
            (0, 165, 255),
        )
    for phone_index in sorted(instant_phone_matches.keys() - phones_in_hand):
        if instant_phone_matches.get(phone_index) not in person_to_seat:
            continue
        phone_bounds, confidence, _ = phones[phone_index]
        draw_detection(
            annotated,
            phone_bounds,
            f"PHONE CHECKING {confidence:.2f}",
            (255, 170, 55),
        )

    if show_heatmap_var.get():
        annotated = apply_person_heatmap(annotated, person_heatmap)
    draw_chair_zones(annotated, frame_width, frame_height)

    encoded, jpeg_frame = cv2.imencode(
        ".jpg",
        annotated,
        [cv2.IMWRITE_JPEG_QUALITY, 85],
    )
    if not encoded:
        raise OSError("Could not encode the latest frame for the browser stream.")
    with latest_frame_lock:
        latest_jpeg_frame = jpeg_frame.tobytes()

    cv2.imwrite("output.jpg", annotated)

    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    target_width = max(1, video_canvas.winfo_width())
    target_height = max(1, video_canvas.winfo_height())
    scale = min(target_width / image.width, target_height / image.height)
    image = image.resize(
        (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
        Image.Resampling.LANCZOS,
    )
    display_geometry = (
        max(0, (target_width - image.width) // 2),
        max(0, (target_height - image.height) // 2),
        image.width,
        image.height,
        frame_width,
        frame_height,
    )
    photo = ImageTk.PhotoImage(image=image)
    image_x, image_y = display_geometry[:2]
    if canvas_frame_item is None:
        canvas_frame_item = video_canvas.create_image(
            image_x,
            image_y,
            image=photo,
            anchor="nw",
            tags=("camera-frame",),
        )
    else:
        video_canvas.coords(canvas_frame_item, image_x, image_y)
        video_canvas.itemconfigure(canvas_frame_item, image=photo)
    video_canvas.tag_lower(canvas_frame_item)
    video_canvas.image = photo

    window.after(30, update_frame)


window.protocol("WM_DELETE_WINDOW", stop_camera)

try:
    web_server = ThreadingHTTPServer((browser_host, browser_port), LiveCameraHandler)
except OSError as error:
    camera.release()
    raise RuntimeError(
        f"Could not start the browser stream at http://{browser_host}:{browser_port}/"
    ) from error
threading.Thread(
    target=web_server.serve_forever,
    name="local-camera-stream",
    daemon=True,
).start()

threading.Thread(
    target=capture_camera_frames,
    name="cctv-frame-capture",
    daemon=True,
).start()

threading.Thread(
    target=detect_phone_candidates,
    name="rfdetr-phone-detection",
    daemon=True,
).start()

window.after(0, update_frame)
window.mainloop()