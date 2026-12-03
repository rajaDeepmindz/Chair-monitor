import csv
import json
import math
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import TypedDict

REPORT_WINDOW_START = time(10, 0)
REPORT_WINDOW_END = time(18, 30)
REPORT_WINDOW_LABEL = "10:00-18:30"
REPORT_WINDOW_SECONDS = 30_600


class DailySeatReport(TypedDict):
    date: str
    observed_seconds: float
    skipped_gaps: int
    seats: dict[str, float]


class SeatReportSummary(TypedDict):
    monitored_seconds: float
    occupied_seconds_by_seat: dict[str, float]
    total_occupied_seconds: float
    average_occupied_seats: float
    window_coverage_percent: float


def new_daily_report(report_date: date, seat_names: list[str]) -> DailySeatReport:
    return {
        "date": report_date.isoformat(),
        "observed_seconds": 0.0,
        "skipped_gaps": 0,
        "seats": {name: 0.0 for name in seat_names},
    }


def load_daily_report(
    path: Path,
    report_date: date,
    seat_names: list[str],
) -> DailySeatReport:
    if not path.exists():
        return new_daily_report(report_date, seat_names)

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read seat report data from {path}: {error}"
        ) from error

    if not isinstance(payload, dict) or payload.get("date") != report_date.isoformat():
        return new_daily_report(report_date, seat_names)

    observed_seconds = payload.get("observed_seconds")
    skipped_gaps = payload.get("skipped_gaps", 0)
    saved_seats = payload.get("seats")
    if (
        isinstance(observed_seconds, bool)
        or not isinstance(observed_seconds, (int, float))
        or not math.isfinite(observed_seconds)
        or observed_seconds < 0
        or isinstance(skipped_gaps, bool)
        or not isinstance(skipped_gaps, int)
        or skipped_gaps < 0
        or not isinstance(saved_seats, dict)
    ):
        raise ValueError(f"Invalid seat report data in {path}.")

    seats: dict[str, float] = {}
    for name in seat_names:
        value = saved_seats.get(name, 0.0)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"Invalid occupancy time for seat '{name}' in {path}.")
        seats[name] = float(value)

    return {
        "date": report_date.isoformat(),
        "observed_seconds": float(observed_seconds),
        "skipped_gaps": skipped_gaps,
        "seats": seats,
    }


def save_daily_report(path: Path, report: DailySeatReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(path)


def add_observed_interval(
    report: DailySeatReport,
    start: datetime,
    end: datetime,
    occupied_seats: set[str],
) -> float:
    if end <= start:
        return 0.0

    window_start, window_end = _report_window_bounds(report)
    overlap_start = max(start, window_start)
    overlap_end = min(end, window_end)
    elapsed = max(0.0, (overlap_end - overlap_start).total_seconds())
    if elapsed == 0:
        return 0.0

    report["observed_seconds"] += elapsed
    for name in occupied_seats:
        report["seats"][name] = report["seats"].get(name, 0.0) + elapsed
    return elapsed


def _report_window_bounds(report: DailySeatReport) -> tuple[datetime, datetime]:
    report_date = date.fromisoformat(report["date"])
    return (
        datetime.combine(report_date, REPORT_WINDOW_START),
        datetime.combine(report_date, REPORT_WINDOW_END),
    )


def _interval_overlaps_report_window(
    report: DailySeatReport,
    start: datetime,
    end: datetime,
) -> bool:
    window_start, window_end = _report_window_bounds(report)
    if end > start:
        return start < window_end and end > window_start
    return window_start <= start <= window_end or window_start <= end <= window_end


def add_sampled_interval(
    report: DailySeatReport,
    previous_capture_time: datetime | None,
    current_capture_time: datetime,
    previous_occupied_seats: set[str],
    elapsed_seconds: float | None,
    max_gap_seconds: float,
    current_occupied_seats: set[str] | None = None,
) -> float:
    if previous_capture_time is None or elapsed_seconds is None:
        return 0.0
    if (
        elapsed_seconds <= 0
        or elapsed_seconds > max_gap_seconds
        or current_capture_time <= previous_capture_time
    ):
        if _interval_overlaps_report_window(
            report,
            previous_capture_time,
            current_capture_time,
        ):
            report["skipped_gaps"] += 1
        return 0.0
    interval_start = current_capture_time - timedelta(seconds=elapsed_seconds)
    midpoint = interval_start + timedelta(seconds=elapsed_seconds / 2)
    return add_observed_interval(
        report,
        interval_start,
        midpoint,
        previous_occupied_seats,
    ) + add_observed_interval(
        report,
        midpoint,
        current_capture_time,
        current_occupied_seats
        if current_occupied_seats is not None
        else previous_occupied_seats,
    )


def summarize_daily_report(
    report: DailySeatReport,
    seat_names: list[str],
) -> SeatReportSummary:
    monitored_seconds = report["observed_seconds"]
    occupied_seconds_by_seat = {
        name: report["seats"].get(name, 0.0) for name in seat_names
    }
    total_occupied_seconds = sum(occupied_seconds_by_seat.values())
    return {
        "monitored_seconds": monitored_seconds,
        "occupied_seconds_by_seat": occupied_seconds_by_seat,
        "total_occupied_seconds": total_occupied_seconds,
        "average_occupied_seats": (
            total_occupied_seconds / monitored_seconds if monitored_seconds else 0.0
        ),
        "window_coverage_percent": min(
            monitored_seconds / REPORT_WINDOW_SECONDS * 100,
            100.0,
        ),
    }


def write_daily_report_csv(
    path: Path,
    report: DailySeatReport,
    seat_names: list[str],
    camera_label: str | None = None,
    max_sample_gap_seconds: float | None = None,
) -> None:
    summary = summarize_daily_report(report, seat_names)
    with path.open("w", newline="", encoding="utf-8-sig") as report_file:
        writer = csv.writer(report_file)
        columns = [
            "Date",
            "Reporting window",
            "Seat",
            "Configured seats",
            "Monitored time (seconds)",
            "Occupied time (seconds)",
            "Occupied time",
            "Average occupied seats",
            "Average seat occupancy",
            "Full-window recorded (%)",
            "Long sample gaps excluded",
            "Maximum accepted sample gap (seconds)",
        ]
        writer.writerow((["Camera"] if camera_label is not None else []) + columns)
        for name in seat_names:
            occupied_seconds = summary["occupied_seconds_by_seat"][name]
            average_for_seat = (
                occupied_seconds / summary["monitored_seconds"]
                if summary["monitored_seconds"]
                else 0.0
            )
            row = [
                report["date"],
                REPORT_WINDOW_LABEL,
                name,
                len(seat_names),
                f"{summary['monitored_seconds']:.2f}",
                f"{occupied_seconds:.2f}",
                _format_duration(occupied_seconds),
                "",
                f"{average_for_seat:.4f}",
                f"{summary['window_coverage_percent']:.2f}",
                report["skipped_gaps"],
                (
                    f"{max_sample_gap_seconds:.2f}"
                    if max_sample_gap_seconds is not None
                    else ""
                ),
            ]
            writer.writerow(([camera_label] if camera_label is not None else []) + row)
        total_row = [
            report["date"],
            REPORT_WINDOW_LABEL,
            "TOTAL",
            len(seat_names),
            f"{summary['monitored_seconds']:.2f}",
            f"{summary['total_occupied_seconds']:.2f}",
            _format_duration(summary["total_occupied_seconds"]),
            f"{summary['average_occupied_seats']:.4f}",
            "",
            f"{summary['window_coverage_percent']:.2f}",
            report["skipped_gaps"],
            (
                f"{max_sample_gap_seconds:.2f}"
                if max_sample_gap_seconds is not None
                else ""
            ),
        ]
        writer.writerow(
            ([camera_label] if camera_label is not None else []) + total_row
        )


def _format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"
    return f"{minutes:02d}:{seconds_part:02d}"
