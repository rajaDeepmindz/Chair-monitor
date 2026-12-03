import csv
import json
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

from seat_reporting import (
    add_sampled_interval,
    add_observed_interval,
    load_daily_report,
    new_daily_report,
    save_daily_report,
    summarize_daily_report,
    write_daily_report_csv,
)


class SeatReportingTests(unittest.TestCase):
    def test_intervals_are_clipped_to_the_daily_reporting_window(self):
        report = new_daily_report(date(2026, 12, 2), ["Desk A", "Desk B"])

        add_observed_interval(
            report,
            datetime(2026, 12, 2, 9, 59, 58),
            datetime(2026, 12, 2, 10, 0, 2),
            {"Desk A"},
        )
        add_observed_interval(
            report,
            datetime(2026, 12, 2, 18, 29, 58),
            datetime(2026, 12, 2, 18, 30, 2),
            {"Desk B"},
        )

        summary = summarize_daily_report(report, ["Desk A", "Desk B"])
        self.assertEqual(summary["monitored_seconds"], 4)
        self.assertEqual(summary["occupied_seconds_by_seat"], {"Desk A": 2, "Desk B": 2})
        self.assertEqual(summary["total_occupied_seconds"], 4)
        self.assertEqual(summary["average_occupied_seats"], 1)

    def test_long_sampling_gaps_are_excluded_from_occupancy_and_coverage(self):
        report_date = date(2026, 12, 2)
        report = new_daily_report(report_date, ["Desk A"])

        add_sampled_interval(
            report,
            datetime(2026, 12, 2, 10, 0),
            datetime(2026, 12, 2, 10, 10),
            {"Desk A"},
            10,
            3,
        )
        add_sampled_interval(
            report,
            datetime(2026, 12, 2, 10, 10),
            datetime(2026, 12, 2, 10, 10, 1),
            {"Desk A"},
            1,
            3,
        )
        add_sampled_interval(
            report,
            datetime(2026, 12, 2, 9, 0),
            datetime(2026, 12, 2, 9, 10),
            {"Desk A"},
            600,
            3,
        )

        summary = summarize_daily_report(report, ["Desk A"])
        self.assertEqual(report["skipped_gaps"], 1)
        self.assertEqual(summary["monitored_seconds"], 1)
        self.assertEqual(summary["occupied_seconds_by_seat"]["Desk A"], 1)
        self.assertAlmostEqual(summary["window_coverage_percent"], 100 / 30_600)

    def test_seat_transition_duration_is_split_at_the_sample_midpoint(self):
        report = new_daily_report(date(2026, 12, 2), ["Desk A"])

        add_sampled_interval(
            report,
            datetime(2026, 12, 2, 10, 0),
            datetime(2026, 12, 2, 10, 0, 10),
            set(),
            10,
            15,
            {"Desk A"},
        )
        add_sampled_interval(
            report,
            datetime(2026, 12, 2, 10, 0, 10),
            datetime(2026, 12, 2, 10, 0, 20),
            {"Desk A"},
            10,
            15,
            set(),
        )

        self.assertEqual(report["observed_seconds"], 20)
        self.assertEqual(report["seats"]["Desk A"], 10)

    def test_wall_clock_adjustments_cannot_inflate_sampled_occupancy(self):
        report = new_daily_report(date(2026, 12, 2), ["Desk A"])

        add_sampled_interval(
            report,
            datetime(2026, 12, 2, 10, 0),
            datetime(2026, 12, 2, 10, 30),
            {"Desk A"},
            1,
            3,
        )
        add_sampled_interval(
            report,
            datetime(2026, 12, 2, 10, 30),
            datetime(2026, 12, 2, 10, 0),
            {"Desk A"},
            1,
            3,
        )

        self.assertEqual(report["observed_seconds"], 1)
        self.assertEqual(report["seats"]["Desk A"], 1)
        self.assertEqual(report["skipped_gaps"], 1)

    def test_daily_report_persists_and_resets_for_a_new_date(self):
        report_date = date(2026, 12, 2)
        report = new_daily_report(report_date, ["Desk A"])
        add_observed_interval(
            report,
            datetime(2026, 12, 2, 10, 0),
            datetime(2026, 12, 2, 10, 5),
            {"Desk A"},
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "reports" / "daily.json"
            save_daily_report(path, report)

            restored = load_daily_report(path, report_date, ["Desk A", "Desk B"])
            next_day = load_daily_report(
                path,
                date(2026, 12, 3),
                ["Desk A", "Desk B"],
            )

        self.assertEqual(restored["observed_seconds"], 300)
        self.assertEqual(restored["seats"], {"Desk A": 300, "Desk B": 0})
        self.assertEqual(next_day["observed_seconds"], 0)
        self.assertEqual(next_day["seats"], {"Desk A": 0, "Desk B": 0})

    def test_existing_daily_data_without_gap_count_still_loads(self):
        report_date = date(2026, 12, 2)
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "daily.json"
            path.write_text(
                json.dumps(
                    {
                        "date": report_date.isoformat(),
                        "observed_seconds": 30,
                        "seats": {"Desk A": 12},
                    }
                ),
                encoding="utf-8",
            )

            restored = load_daily_report(path, report_date, ["Desk A"])

        self.assertEqual(restored["observed_seconds"], 30)
        self.assertEqual(restored["skipped_gaps"], 0)
        self.assertEqual(restored["seats"]["Desk A"], 12)

    def test_csv_has_each_seat_and_an_aggregate_row(self):
        report = new_daily_report(date(2026, 12, 2), ["Desk A", "Desk B"])
        report["observed_seconds"] = 600
        report["skipped_gaps"] = 2
        report["seats"]["Desk A"] = 300
        report["seats"]["Desk B"] = 150

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "report.csv"
            write_daily_report_csv(path, report, ["Desk A", "Desk B"])
            with path.open(newline="", encoding="utf-8-sig") as report_file:
                rows = list(csv.DictReader(report_file))

        self.assertEqual([row["Seat"] for row in rows], ["Desk A", "Desk B", "TOTAL"])
        self.assertEqual(rows[-1]["Occupied time (seconds)"], "450.00")
        self.assertEqual(rows[-1]["Average occupied seats"], "0.7500")
        self.assertEqual(rows[0]["Average seat occupancy"], "0.5000")
        self.assertEqual(rows[-1]["Long sample gaps excluded"], "2")
        self.assertEqual(rows[-1]["Full-window recorded (%)"], "1.96")

    def test_csv_can_include_camera_label(self):
        report = new_daily_report(date(2026, 12, 2), ["Desk A"])

        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "report.csv"
            write_daily_report_csv(
                path,
                report,
                ["Desk A"],
                "Camera 2",
                max_sample_gap_seconds=25,
            )
            with path.open(newline="", encoding="utf-8-sig") as report_file:
                rows = list(csv.DictReader(report_file))

        self.assertEqual(rows[0]["Camera"], "Camera 2")
        self.assertEqual([row["Seat"] for row in rows], ["Desk A", "TOTAL"])
        self.assertEqual(rows[0]["Maximum accepted sample gap (seconds)"], "25.00")


if __name__ == "__main__":
    unittest.main()
