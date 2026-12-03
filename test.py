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
