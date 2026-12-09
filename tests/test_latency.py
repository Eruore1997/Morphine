"""Latency calculator tests — probes, percentiles, CSV/JSON export."""

from __future__ import annotations

import csv
import json
import time

from morphcast.latency import LatencyMonitor


def test_stage_timing_records_samples():
    mon = LatencyMonitor()
    mon.start_frame()
    with mon.stage("transform"):
        time.sleep(0.005)
    e2e = mon.finish_frame(fps=30.0)
    snap = mon.snapshot()
    assert e2e >= 5.0
    assert snap["stages"]["transform"]["n"] == 1
    assert snap["stages"]["transform"]["mean"] >= 5.0
    assert snap["e2e"]["n"] == 1
    assert snap["fps"] == 30.0


def test_input_probes_camera_and_audio():
    mon = LatencyMonitor()
    mon.start_frame()
    mon.note_camera_input(read_ms=12.5, age_ms=38.0)
    mon.note_audio_input(age_ms=11.0, buffer_ms=320.0)
    mon.finish_frame()
    snap = mon.snapshot()
    assert snap["input"]["cam_read_ms"] == 12.5
    assert snap["input"]["cam_age_ms"] == 38.0
    assert snap["input"]["mic_age_ms"] == 11.0
    assert snap["input"]["mic_buffer_ms"] == 320.0
    assert snap["stages"]["input.camera_age"]["n"] == 1


def test_percentiles_and_summary_line():
    mon = LatencyMonitor(history=100)
    for i in range(1, 101):
        mon.start_frame()
        mon._stat("matte").add(float(i))  # deterministic distribution 1..100 ms
        mon.finish_frame()
    snap = mon.snapshot()
    assert snap["stages"]["matte"]["p50"] == 50.0
    assert snap["stages"]["matte"]["p95"] == 95.0
    assert snap["stages"]["matte"]["max"] == 100.0
    line = mon.summary_line()
    assert "E2E" in line and "matte" in line


def test_summary_line_empty():
    assert "no frames" in LatencyMonitor().summary_line()


def test_csv_and_json_export(tmp_path):
    mon = LatencyMonitor()
    for _ in range(5):
        mon.start_frame()
        mon.note_camera_input(read_ms=10.0, age_ms=40.0)
        with mon.stage("transform"):
            pass
        mon.finish_frame(fps=24.0)
    csv_path = tmp_path / "latency.csv"
    rows = mon.write_csv(str(csv_path))
    assert rows == 5
    with open(csv_path) as fh:
        parsed = list(csv.DictReader(fh))
    assert len(parsed) == 5
    assert {"e2e_ms", "fps", "cam_read_ms", "cam_age_ms", "mic_age_ms",
            "mic_buffer_ms", "stage_transform"} <= set(parsed[0])

    json_path = tmp_path / "latency.json"
    mon.write_json(str(json_path))
    snap = json.loads(json_path.read_text())
    assert snap["frames"] == 5 and "stages" in snap and "e2e" in snap


def test_report_text_has_all_probes():
    mon = LatencyMonitor()
    mon.start_frame()
    mon.note_camera_input(9.0, 30.0)
    mon.note_audio_input(12.0, 300.0)
    with mon.stage("pipeline"):
        pass
    mon.finish_frame(fps=29.0)
    text = mon.report_text()
    assert "E2E (frame budget)" in text
    assert "pipeline" in text
    assert "camera read" in text and "audio buffered" in text
