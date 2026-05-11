from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.config_loader import ConfigError, load_client_config
from demo.demo_app import DemoWindow, UI_TEXT, build_startup_status_text
from demo.playback_cache import PlaybackCache, TimelineMarker, classify_difference_marker, compute_iou_xywh
from demo.sequence_loader import SequencePaths, SequenceResolver
from demo.widgets import InfoPanel, PlaybackTimeline, VideoPanel, draw_bbox_overlays
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication


def _solid_frame(rgb):
    frame = np.zeros((18, 24, 3), dtype=np.uint8)
    frame[:, :] = np.array(rgb, dtype=np.uint8)
    return frame


def _get_qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class FakeTimer:
    def __init__(self, active: bool = False):
        self.active = active
        self.started_intervals = []
        self.stop_calls = 0

    def isActive(self):
        return self.active

    def start(self, interval_ms):
        self.active = True
        self.started_intervals.append(interval_ms)

    def stop(self):
        self.active = False
        self.stop_calls += 1


def _build_window_with_cache():
    window = DemoWindow.__new__(DemoWindow)
    window.timer = FakeTimer(active=True)
    window.pause_button = Mock()
    window.display_fps = 6
    window.frame_idx = 0
    window.playback_state = "live_playing"
    window.replay_cursor = None
    window.playback_cache = PlaybackCache()
    window._show_cached_frame = Mock()
    window._update_header_status = Mock()
    window.sequence = type("Seq", (), {"frame_count": 20})()
    window.playback_cache.store_frame(
        2,
        _solid_frame((255, 0, 0)),
        None,
        {"score": 0.9},
        None,
        TimelineMarker.NEUTRAL,
    )
    window.playback_cache.store_frame(
        3,
        _solid_frame((0, 255, 0)),
        None,
        {"score": 0.8},
        None,
        TimelineMarker.NEUTRAL,
    )
    return window


def _build_start_window(init_mode: str):
    window = DemoWindow.__new__(DemoWindow)
    window.sequence_combo = Mock()
    window.sequence_combo.currentText.return_value = "demo-seq"
    window.resolver = Mock()
    window.compare_checkbox = Mock()
    window.compare_checkbox.isChecked.return_value = True
    window.init_mode_combo = Mock()
    window.init_mode_combo.currentData.return_value = init_mode
    window.health_timer = Mock()
    window._set_start_controls_enabled = Mock()
    window.logger = Mock()
    window.reset_demo = Mock()
    window._start_startup_worker = Mock()
    window._update_header_status = Mock()
    window.server_connected = True
    return window


def test_startup_status_text_uses_readable_chinese_labels():
    assert build_startup_status_text("idle") == "空闲"
    assert build_startup_status_text("error") == "错误"


def test_demo_ui_text_uses_readable_chinese_labels():
    assert UI_TEXT["window_title"] == "GAFTrack 跟踪演示系统"
    assert UI_TEXT["pause_button"] == "暂停"
    assert UI_TEXT["reset_button"] == "重置"
    assert UI_TEXT["compare_checkbox"] == "对比模式"
    assert UI_TEXT["gate_checkbox"] == "显示门控"
    assert UI_TEXT["curve_checkbox"] == "显示曲线"
    assert UI_TEXT["sequence_status"] == "序列："
    assert UI_TEXT["frame_status"] == "帧号："
    assert UI_TEXT["server_status_unknown"] == "服务器：未知"
    assert UI_TEXT["hint_connect_ssh"] == "如未连接，请先建立 SSH 隧道"


def _build_runtime_render_window(
    *,
    init_mode: str,
    gt_compare_enabled: bool,
    sequence=None,
):
    if sequence is None:
        sequence = SimpleNamespace(
            seq_name="demo-seq",
            visible_frames=["visible.jpg"],
            infrared_frames=["infrared.jpg"],
            frame_count=1,
            ground_truth_boxes=[[0.0, 0.0, 10.0, 10.0]],
        )

    window = DemoWindow.__new__(DemoWindow)
    window.timer = FakeTimer(active=False)
    window.pause_button = Mock()
    window.startup_worker = None
    window.fetch_workers = {}
    window.sessions = {}
    window.remote = Mock()
    window.logger = Mock()
    window.sequence = sequence
    window.frame_idx = 0
    window.current_bbox = [1.0, 2.0, 3.0, 4.0]
    window.latest_outputs = {
        "full_gafm": {"bbox": [0.0, 0.0, 10.0, 10.0], "best_score": 0.95, "gate_weights": [0.7, 0.3]},
        "baseline": {"bbox": [7.5, 0.0, 10.0, 10.0], "best_score": 0.45},
    }
    window.compare_requested = True
    window.baseline_failed = False
    window.baseline_error = ""
    window.server_connected = True
    window.display_fps = 6
    window.difference_iou_threshold = 0.2
    window.playback_cache = PlaybackCache()
    window.playback_state = "live_paused"
    window.replay_cursor = None
    window.result_buffer_full = {}
    window.result_buffer_baseline = {}
    window.next_fetch_frame_full = 1
    window.next_fetch_frame_baseline = 1
    window.next_display_frame = 1
    window.buffer_ready = True
    window.init_mode = init_mode
    window.gt_compare_enabled = gt_compare_enabled

    window.full_panel = Mock()
    window.full_panel.image_label = Mock()
    window.base_panel = Mock()
    window.base_panel.image_label = Mock()
    window.base_panel.isVisible.return_value = True
    window.full_info = Mock()
    window.base_info = Mock()
    window.curve_widget = Mock()
    window.timeline = Mock()
    window.sequence_status = Mock()
    window.frame_status = Mock()
    window.mode_status = Mock()
    window.server_status = Mock()
    window.status = Mock()

    window.compare_checkbox = Mock()
    window.compare_checkbox.isChecked.return_value = True
    window.gate_checkbox = Mock()
    window.gate_checkbox.isChecked.return_value = True
    window.curve_checkbox = Mock()
    window.curve_checkbox.isChecked.return_value = False
    window.score_checkbox = Mock()
    window.score_checkbox.isChecked.return_value = False
    window.score_trend = Mock()
    window.init_mode_combo = Mock()
    window.init_mode_combo.currentData.return_value = init_mode

    window.health_timer = Mock()
    window._set_start_controls_enabled = Mock()
    window._update_header_status = Mock()
    window._prime_initial_batches = Mock()
    window.client_cfg = {"health_check_interval_ms": 3000}
    return window


def test_client_config_loads_difference_iou_threshold(tmp_path):
    config_path = tmp_path / "client.yaml"
    config_path.write_text(
        "\n".join(
            [
                "client:",
                '  api_base_url: "http://127.0.0.1:8010"',
                '  dataset_root: "./data/lasher/testingset"',
                "  compare_mode: true",
                "  show_score: true",
                "  show_gate_weights: true",
                "  show_gate_curve: true",
                "  playback_interval_ms: 40",
                "  display_fps: 6",
                "  initial_buffer_seconds: 0.8",
                "  batch_size: 12",
                "  buffer_low_watermark: 8",
                "  buffer_high_watermark: 24",
                "  difference_iou_threshold: 0.2",
                "",
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_client_config(str(config_path))

    assert loaded["client"]["difference_iou_threshold"] == 0.2


def test_client_config_rejects_out_of_range_difference_threshold(tmp_path):
    config_path = tmp_path / "client.yaml"
    config_path.write_text(
        "\n".join(
            [
                "client:",
                '  api_base_url: "http://127.0.0.1:8010"',
                '  dataset_root: "./data/lasher/testingset"',
                "  compare_mode: true",
                "  show_score: true",
                "  show_gate_weights: true",
                "  show_gate_curve: true",
                "  playback_interval_ms: 40",
                "  display_fps: 6",
                "  initial_buffer_seconds: 0.8",
                "  batch_size: 12",
                "  buffer_low_watermark: 8",
                "  buffer_high_watermark: 24",
                "  difference_iou_threshold: 1.2",
                "",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_client_config(str(config_path))


def test_client_config_rejects_nonnumeric_difference_threshold_text(tmp_path):
    config_path = tmp_path / "client.yaml"
    config_path.write_text(
        "\n".join(
            [
                "client:",
                '  api_base_url: "http://127.0.0.1:8010"',
                '  dataset_root: "./data/lasher/testingset"',
                "  compare_mode: true",
                "  show_score: true",
                "  show_gate_weights: true",
                "  show_gate_curve: true",
                "  playback_interval_ms: 40",
                "  display_fps: 6",
                "  initial_buffer_seconds: 0.8",
                "  batch_size: 12",
                "  buffer_low_watermark: 8",
                "  buffer_high_watermark: 24",
                '  difference_iou_threshold: "oops"',
                "",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_client_config(str(config_path))


def test_client_config_rejects_boolean_difference_threshold(tmp_path):
    config_path = tmp_path / "client.yaml"
    config_path.write_text(
        "\n".join(
            [
                "client:",
                '  api_base_url: "http://127.0.0.1:8010"',
                '  dataset_root: "./data/lasher/testingset"',
                "  compare_mode: true",
                "  show_score: true",
                "  show_gate_weights: true",
                "  show_gate_curve: true",
                "  playback_interval_ms: 40",
                "  display_fps: 6",
                "  initial_buffer_seconds: 0.8",
                "  batch_size: 12",
                "  buffer_low_watermark: 8",
                "  buffer_high_watermark: 24",
                "  difference_iou_threshold: true",
                "",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ConfigError):
        load_client_config(str(config_path))


def test_sequence_resolver_prefers_visible_gt_before_init_and_infrared(tmp_path):
    seq_dir = tmp_path / "seq1"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")

    (seq_dir / "visible.txt").write_text("1,2,3,4\n", encoding="utf-8")
    (seq_dir / "init.txt").write_text("9,9,9,9\n", encoding="utf-8")
    (seq_dir / "infrared.txt").write_text("8,8,8,8\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq1")

    assert resolved.ground_truth_source == str(seq_dir / "visible.txt")
    assert resolved.ground_truth_boxes == [[1.0, 2.0, 3.0, 4.0]]


def test_sequence_resolver_uses_init_gt_when_visible_missing(tmp_path):
    seq_dir = tmp_path / "seq2"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")

    (seq_dir / "init.txt").write_text("5 6 7 8\n", encoding="utf-8")
    (seq_dir / "infrared.txt").write_text("8,8,8,8\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq2")

    assert resolved.ground_truth_source == str(seq_dir / "init.txt")
    assert resolved.ground_truth_boxes == [[5.0, 6.0, 7.0, 8.0]]


def test_sequence_resolver_uses_infrared_gt_when_higher_priority_missing(tmp_path):
    seq_dir = tmp_path / "seq3"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")

    (seq_dir / "infrared.txt").write_text("9,10,11,12\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq3")

    assert resolved.ground_truth_source == str(seq_dir / "infrared.txt")
    assert resolved.ground_truth_boxes == [[9.0, 10.0, 11.0, 12.0]]


def test_sequence_resolver_exposes_initial_bbox_from_init_file_even_when_visible_gt_wins(tmp_path):
    seq_dir = tmp_path / "seq_init_bbox"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")

    (seq_dir / "visible.txt").write_text("1,2,3,4\n2,3,4,5\n", encoding="utf-8")
    (seq_dir / "init.txt").write_text("9,8,7,6\n11,12,13,14\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq_init_bbox")

    assert resolved.initial_bbox == [9.0, 8.0, 7.0, 6.0]
    assert resolved.initial_bbox_source == str(seq_dir / "init.txt")
    assert resolved.initial_bbox_error is None
    assert resolved.ground_truth_source == str(seq_dir / "visible.txt")
    assert resolved.ground_truth_boxes == [[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0]]


def test_sequence_resolver_leaves_initial_bbox_empty_when_init_missing(tmp_path):
    seq_dir = tmp_path / "seq_missing_init"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")
    (seq_dir / "visible.txt").write_text("1,2,3,4\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq_missing_init")

    assert resolved.initial_bbox is None
    assert resolved.initial_bbox_source is None
    assert resolved.initial_bbox_error is None
    assert resolved.ground_truth_source == str(seq_dir / "visible.txt")


def test_sequence_resolver_records_initial_bbox_error_without_breaking_visible_gt(tmp_path):
    seq_dir = tmp_path / "seq_bad_init"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")
    (seq_dir / "visible.txt").write_text("1,2,3,4\n", encoding="utf-8")
    (seq_dir / "init.txt").write_text("9,8,7\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq_bad_init")

    assert resolved.initial_bbox is None
    assert resolved.initial_bbox_source == str(seq_dir / "init.txt")
    assert "Malformed initial bbox row" in resolved.initial_bbox_error
    assert resolved.ground_truth_boxes == [[1.0, 2.0, 3.0, 4.0]]
    assert resolved.ground_truth_source == str(seq_dir / "visible.txt")


def test_sequence_resolver_falls_back_to_infrared_gt_when_init_is_malformed(tmp_path):
    seq_dir = tmp_path / "seq_bad_init_fallback"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")
    (seq_dir / "init.txt").write_text("9,8,7\n", encoding="utf-8")
    (seq_dir / "infrared.txt").write_text("4,5,6,7\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq_bad_init_fallback")

    assert resolved.initial_bbox is None
    assert resolved.initial_bbox_source == str(seq_dir / "init.txt")
    assert "Malformed initial bbox row" in resolved.initial_bbox_error
    assert resolved.ground_truth_boxes == [[4.0, 5.0, 6.0, 7.0]]
    assert resolved.ground_truth_source == str(seq_dir / "infrared.txt")


def test_sequence_resolver_records_empty_init_as_nonfatal_initial_bbox_error(tmp_path):
    seq_dir = tmp_path / "seq_empty_init"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")
    (seq_dir / "init.txt").write_text("\n \n", encoding="utf-8")
    (seq_dir / "infrared.txt").write_text("7,8,9,10\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq_empty_init")

    assert resolved.initial_bbox is None
    assert resolved.initial_bbox_source == str(seq_dir / "init.txt")
    assert resolved.initial_bbox_error is not None
    assert resolved.ground_truth_boxes == [[7.0, 8.0, 9.0, 10.0]]
    assert resolved.ground_truth_source == str(seq_dir / "infrared.txt")


def test_sequence_paths_preserves_ground_truth_positional_init_slots():
    sequence = SequencePaths(
        "demo-seq",
        ["visible/0001.jpg"],
        ["infrared/0001.jpg"],
        [[1.0, 2.0, 3.0, 4.0]],
        "visible.txt",
    )

    assert sequence.ground_truth_boxes == [[1.0, 2.0, 3.0, 4.0]]
    assert sequence.ground_truth_source == "visible.txt"
    assert sequence.initial_bbox is None
    assert sequence.initial_bbox_source is None
    assert sequence.initial_bbox_error is None


def test_sequence_resolver_allows_malformed_init_without_any_gt_fallback(tmp_path):
    seq_dir = tmp_path / "seq_bad_init_no_fallback"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")
    (seq_dir / "init.txt").write_text("9,8,7\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq_bad_init_no_fallback")

    assert resolved.initial_bbox is None
    assert resolved.initial_bbox_source == str(seq_dir / "init.txt")
    assert "Malformed initial bbox row" in resolved.initial_bbox_error
    assert resolved.ground_truth_boxes is None
    assert resolved.ground_truth_source is None


def test_classify_difference_marker_uses_signed_threshold():
    assert classify_difference_marker(0.2, threshold=0.1) == TimelineMarker.FULL_ADVANTAGE
    assert classify_difference_marker(-0.2, threshold=0.1) == TimelineMarker.BASELINE_ADVANTAGE
    assert classify_difference_marker(0.05, threshold=0.1) == TimelineMarker.NEUTRAL
    assert classify_difference_marker(None, threshold=0.1) == TimelineMarker.NEUTRAL


def test_classify_difference_marker_marks_exact_threshold_boundaries():
    assert classify_difference_marker(0.1, threshold=0.1) == TimelineMarker.FULL_ADVANTAGE
    assert classify_difference_marker(-0.1, threshold=0.1) == TimelineMarker.BASELINE_ADVANTAGE


def test_compute_iou_xywh_returns_overlap_ratio():
    iou = compute_iou_xywh([0, 0, 10, 10], [5, 5, 10, 10])
    assert round(iou, 3) == 0.143


def test_compute_iou_xywh_returns_zero_for_none_or_malformed_boxes():
    assert compute_iou_xywh(None, [0, 0, 10, 10]) == 0.0
    assert compute_iou_xywh([0, 0], [0, 0, 10, 10]) == 0.0
    assert compute_iou_xywh([0, 0, float("nan"), 10], [0, 0, 10, 10]) == 0.0
    assert compute_iou_xywh([0, 0, 10, 10], [0, 0, float("inf"), 10]) == 0.0


def test_sequence_resolver_raises_for_malformed_gt_rows(tmp_path):
    seq_dir = tmp_path / "seq_bad_gt"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")
    (seq_dir / "visible.txt").write_text("1,2,3\n", encoding="utf-8")

    try:
        SequenceResolver(str(tmp_path)).resolve("seq_bad_gt")
        raise AssertionError("Expected RuntimeError for malformed GT row")
    except RuntimeError as exc:
        assert "Malformed ground-truth row" in str(exc)


def test_sequence_resolver_raises_for_nonnumeric_gt_rows(tmp_path):
    seq_dir = tmp_path / "seq_bad_gt_nonnum"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v")
    (infrared_dir / "0001.jpg").write_bytes(b"i")
    (seq_dir / "visible.txt").write_text("1,2,three,4\n", encoding="utf-8")

    try:
        SequenceResolver(str(tmp_path)).resolve("seq_bad_gt_nonnum")
        raise AssertionError("Expected RuntimeError for non-numeric GT row")
    except RuntimeError as exc:
        assert "Malformed ground-truth row" in str(exc)


def test_sequence_resolver_allows_gt_frame_count_mismatch(tmp_path):
    seq_dir = tmp_path / "seq_mismatch_gt"
    visible_dir = seq_dir / "visible"
    infrared_dir = seq_dir / "infrared"
    visible_dir.mkdir(parents=True)
    infrared_dir.mkdir(parents=True)

    (visible_dir / "0001.jpg").write_bytes(b"v1")
    (visible_dir / "0002.jpg").write_bytes(b"v2")
    (infrared_dir / "0001.jpg").write_bytes(b"i1")
    (infrared_dir / "0002.jpg").write_bytes(b"i2")
    (seq_dir / "visible.txt").write_text("1,2,3,4\n", encoding="utf-8")

    resolved = SequenceResolver(str(tmp_path)).resolve("seq_mismatch_gt")

    assert resolved.frame_count == 2
    assert resolved.ground_truth_boxes == [[1.0, 2.0, 3.0, 4.0]]
    assert resolved.ground_truth_source == str(seq_dir / "visible.txt")


def test_playback_cache_round_trips_rendered_frames_and_metadata():
    cache = PlaybackCache(jpeg_quality=90)
    full_frame = _solid_frame((255, 16, 16))
    baseline_frame = _solid_frame((16, 255, 16))
    full_info = {"score": 0.92, "bbox": [1, 2, 3, 4]}
    baseline_info = {"score": 0.71, "bbox": [4, 3, 2, 1]}

    cache.store_frame(
        7,
        full_frame=full_frame,
        baseline_frame=baseline_frame,
        full_info=full_info,
        baseline_info=baseline_info,
        marker=TimelineMarker.FULL_ADVANTAGE,
        iou_full=0.8,
        iou_baseline=0.4,
        delta_iou=0.4,
    )

    entry = cache.get_entry(7)
    decoded_full = cache.get_frame_image(7, "full_gafm")
    decoded_baseline = cache.get_frame_image(7, "baseline")

    assert entry is not None
    assert entry.marker == TimelineMarker.FULL_ADVANTAGE
    assert entry.full_info == full_info
    assert entry.baseline_info == baseline_info
    assert entry.iou_full == 0.8
    assert entry.iou_baseline == 0.4
    assert entry.delta_iou == 0.4
    assert decoded_full.shape == full_frame.shape
    assert decoded_baseline.shape == baseline_frame.shape
    assert decoded_full[:, :, 0].mean() > decoded_full[:, :, 1].mean()
    assert decoded_full[:, :, 0].mean() > decoded_full[:, :, 2].mean()
    assert decoded_baseline[:, :, 1].mean() > decoded_baseline[:, :, 0].mean()
    assert decoded_baseline[:, :, 1].mean() > decoded_baseline[:, :, 2].mean()
    assert cache.cached_range() == (7, 7)



def test_playback_cache_supports_missing_baseline_frame_and_info():
    cache = PlaybackCache(jpeg_quality=90)
    full_frame = _solid_frame((255, 32, 32))
    full_info = {"score": 0.95}

    cache.store_frame(
        11,
        full_frame=full_frame,
        baseline_frame=None,
        full_info=full_info,
        baseline_info=None,
        marker=TimelineMarker.NEUTRAL,
    )

    entry = cache.get_entry(11)

    assert entry is not None
    assert entry.baseline_frame_bytes is None
    assert entry.baseline_info is None


def test_playback_cache_gets_full_gafm_image_and_missing_baseline_returns_none():
    cache = PlaybackCache(jpeg_quality=90)
    full_frame = _solid_frame((255, 24, 24))

    cache.store_frame(
        12,
        full_frame=full_frame,
        baseline_frame=None,
        full_info={"score": 0.88},
        baseline_info=None,
        marker=TimelineMarker.FULL_ADVANTAGE,
    )

    decoded_full = cache.get_frame_image(12, "full_gafm")
    decoded_baseline = cache.get_frame_image(12, "baseline")

    assert decoded_full is not None
    assert decoded_full.shape == full_frame.shape
    assert decoded_full[:, :, 0].mean() > decoded_full[:, :, 1].mean()
    assert decoded_full[:, :, 0].mean() > decoded_full[:, :, 2].mean()
    assert decoded_baseline is None


def test_playback_cache_store_frame_accepts_planned_positional_arguments():
    cache = PlaybackCache(jpeg_quality=90)
    full_frame = _solid_frame((255, 40, 40))
    baseline_frame = _solid_frame((40, 255, 40))

    cache.store_frame(
        13,
        full_frame,
        baseline_frame,
        {"score": 0.91},
        {"score": 0.73},
        TimelineMarker.FULL_ADVANTAGE,
        0.7,
        0.5,
        0.2,
    )

    entry = cache.get_entry(13)
    decoded_full = cache.get_frame_image(13, "full_gafm")

    assert entry.frame_idx == 13
    assert entry.iou_full == 0.7
    assert entry.iou_baseline == 0.5
    assert entry.delta_iou == 0.2
    assert decoded_full is not None
    assert decoded_full.shape == full_frame.shape


def test_playback_cache_snapshots_metadata_on_store():
    cache = PlaybackCache(jpeg_quality=90)
    full_info = {"score": 0.9, "nested": {"label": "before"}}
    baseline_info = {"score": 0.7, "nested": {"label": "baseline-before"}}

    cache.store_frame(
        14,
        _solid_frame((255, 50, 50)),
        _solid_frame((50, 255, 50)),
        full_info,
        baseline_info,
        TimelineMarker.NEUTRAL,
    )

    full_info["score"] = 0.1
    full_info["nested"]["label"] = "after"
    baseline_info["score"] = 0.2
    baseline_info["nested"]["label"] = "baseline-after"

    entry = cache.get_entry(14)

    assert entry.full_info == {"score": 0.9, "nested": {"label": "before"}}
    assert entry.baseline_info == {"score": 0.7, "nested": {"label": "baseline-before"}}


def test_playback_cache_marker_map_sorts_frame_indices():
    cache = PlaybackCache(jpeg_quality=90)

    cache.store_frame(8, _solid_frame((0, 0, 255)), None, {}, None, TimelineMarker.BASELINE_ADVANTAGE)
    cache.store_frame(3, _solid_frame((255, 0, 0)), None, {}, None, TimelineMarker.NEUTRAL)
    cache.store_frame(5, _solid_frame((0, 255, 0)), None, {}, None, TimelineMarker.FULL_ADVANTAGE)

    markers = cache.marker_map()

    assert list(markers.keys()) == [3, 5, 8]
    assert list(markers.values()) == [
        TimelineMarker.NEUTRAL,
        TimelineMarker.FULL_ADVANTAGE,
        TimelineMarker.BASELINE_ADVANTAGE,
    ]


def test_video_panel_rescales_retained_frame_after_resize():
    app = _get_qt_app()
    panel = VideoPanel("Panel")
    try:
        panel.resize(360, 240)
        panel.show()
        panel.set_frame(_solid_frame((255, 0, 0)))
        app.processEvents()
        first_pixmap = panel.image_label.pixmap()
        first_size = first_pixmap.size() if first_pixmap is not None else None

        panel.resize(920, 640)
        app.processEvents()
        second_pixmap = panel.image_label.pixmap()
        second_size = second_pixmap.size() if second_pixmap is not None else None

        assert first_size is not None
        assert second_size is not None
        assert second_size.width() > first_size.width()
        assert second_size.height() > first_size.height()
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()


def test_draw_bbox_overlays_draws_each_overlay_on_both_modalities():
    frame = _solid_frame((0, 0, 0))
    overlays = [
        {"bbox": [1, 2, 4, 5], "color": (0, 255, 255), "label": "GT"},
        {"bbox": [3, 4, 5, 6], "color": (0, 255, 0), "label": "Full"},
    ]

    with patch("demo.widgets.cv2.rectangle") as rectangle, patch("demo.widgets.cv2.putText") as put_text:
        rendered = draw_bbox_overlays(frame, overlays)

    assert rendered.shape == frame.shape
    rect_positions = [call.args[1] for call in rectangle.call_args_list]
    rect_dims = [call.args[2] for call in rectangle.call_args_list]
    text_labels = [call.args[1] for call in put_text.call_args_list]
    text_positions = [call.args[2] for call in put_text.call_args_list]

    assert (1, 2) in rect_positions
    assert (16, 2) in rect_positions
    assert (3, 4) in rect_positions
    assert (18, 4) in rect_positions
    assert (5, 7) in rect_dims
    assert (8, 10) in rect_dims
    assert "GT" in text_labels
    assert "Full" in text_labels
    assert (12, 30) in text_positions
    assert (12, 68) in text_positions


def test_info_panel_update_info_formats_iou_and_placeholder():
    app = _get_qt_app()
    panel = InfoPanel("Demo")
    try:
        panel.update_info("demo-seq", "0/9", 0.95, "Running", [0.7, 0.3], True, 0.74231)
        assert panel.iou_label.text() == "IoU: 0.742"

        panel.update_info("demo-seq", "1/9", None, "Paused", None, False, None)
        assert panel.iou_label.text() == "IoU: -"
    finally:
        panel.close()
        panel.deleteLater()
        app.processEvents()


def test_playback_timeline_clamps_preview_and_seek_to_cached_range():
    app = _get_qt_app()
    timeline = PlaybackTimeline()
    try:
        previewed = []
        committed = []

        timeline.preview_requested.connect(previewed.append)
        timeline.seek_committed.connect(committed.append)

        timeline.set_cached_range(3, 9)
        timeline.set_marker_map({3: TimelineMarker.FULL_ADVANTAGE, 8: TimelineMarker.BASELINE_ADVANTAGE})
        timeline._handle_slider_moved(1)
        timeline.setValue(15)
        timeline._handle_slider_released()

        assert previewed == [3]
        assert committed == [9]
        assert timeline.clamp_to_cached_frame(100) == 9
    finally:
        timeline.close()
        timeline.deleteLater()
        app.processEvents()


def test_playback_timeline_state_follows_cached_range_availability():
    app = _get_qt_app()
    timeline = PlaybackTimeline()
    try:
        assert not timeline.isEnabled()

        timeline.set_cached_range(3, 9)

        assert timeline.isEnabled()
        assert timeline.minimum() == 3
        assert timeline.maximum() == 9

        timeline.clear()

        assert not timeline.isEnabled()
        assert timeline.minimum() == 0
        assert timeline.maximum() == 0
        assert timeline.value() == 0

        timeline.set_cached_range(None, None)

        assert not timeline.isEnabled()
        assert timeline.minimum() == 0
        assert timeline.maximum() == 0
        assert timeline.value() == 0
    finally:
        timeline.close()
        timeline.deleteLater()
        app.processEvents()


def test_playback_timeline_handlers_noop_without_cached_range():
    app = _get_qt_app()
    timeline = PlaybackTimeline()
    try:
        scrubbed = []
        previewed = []
        committed = []

        timeline.scrub_started.connect(scrubbed.append)
        timeline.preview_requested.connect(previewed.append)
        timeline.seek_committed.connect(committed.append)

        timeline._handle_slider_pressed()
        timeline._handle_slider_moved(5)
        timeline._handle_slider_released()

        assert scrubbed == []
        assert previewed == []
        assert committed == []
    finally:
        timeline.close()
        timeline.deleteLater()
        app.processEvents()


def test_playback_timeline_keyboard_step_emits_preview_and_commit_signals():
    app = _get_qt_app()
    timeline = PlaybackTimeline()
    try:
        previewed = []
        committed = []

        timeline.preview_requested.connect(previewed.append)
        timeline.seek_committed.connect(committed.append)
        timeline.set_cached_range(3, 9)
        timeline.resize(320, 32)
        timeline.show()
        timeline.setFocus()
        app.processEvents()

        QTest.keyClick(timeline, Qt.Key_Right)
        app.processEvents()

        assert timeline.value() == 4
        assert previewed == [4]
        assert committed == [4]
    finally:
        timeline.close()
        timeline.deleteLater()
        app.processEvents()


def test_timeline_preview_pauses_live_playback():
    window = _build_window_with_cache()

    DemoWindow._handle_timeline_preview(window, 2)

    assert window.timer.stop_calls == 1
    assert window.playback_state == "timeline_preview"
    window._show_cached_frame.assert_called_once_with(2)


def test_timeline_scrub_started_shows_cached_frame_and_preview_status():
    window = _build_window_with_cache()

    DemoWindow._handle_timeline_scrub_started(window, 3)

    assert window.timer.stop_calls == 1
    assert window.playback_state == "timeline_preview"
    window._show_cached_frame.assert_called_once_with(3)
    window._update_header_status.assert_called_once_with("Timeline Preview")


def test_timeline_seek_keeps_window_paused():
    window = _build_window_with_cache()
    window.timer.active = False

    DemoWindow._handle_timeline_seek(window, 2)

    assert window.frame_idx == 2
    assert window.replay_cursor == 3
    assert window.playback_state == "live_paused"


def test_timeline_seek_updates_paused_status_after_commit():
    window = _build_window_with_cache()
    window.timer.active = False

    DemoWindow._handle_timeline_seek(window, 2)

    window._update_header_status.assert_called_once_with("Paused")


def test_sync_play_pause_button_reflects_timer_state():
    window = DemoWindow.__new__(DemoWindow)
    window.timer = FakeTimer(active=False)
    window.pause_button = Mock()

    DemoWindow._sync_play_pause_button(window)
    window.pause_button.setText.assert_called_once_with(UI_TEXT["play_button"])

    window.pause_button.reset_mock()
    window.timer.active = True
    DemoWindow._sync_play_pause_button(window)
    window.pause_button.setText.assert_called_once_with(UI_TEXT["pause_button"])


def test_timeline_seek_sets_play_button_back_to_play_label():
    window = _build_window_with_cache()
    window.pause_button = Mock()

    DemoWindow._handle_timeline_seek(window, 2)

    assert window.playback_state == "live_paused"
    window.pause_button.setText.assert_called_once_with(UI_TEXT["play_button"])


def test_pause_demo_resume_sets_pause_button_to_pause_label():
    window = _build_window_with_cache()
    window.pause_button = Mock()
    window.timer.active = False
    window.buffer_ready = True
    window.sequence = type("Seq", (), {"frame_count": 20})()
    window.replay_cursor = None

    DemoWindow.pause_demo(window)

    assert window.playback_state == "live_playing"
    window.pause_button.setText.assert_called_once_with(UI_TEXT["pause_button"])


def test_next_frame_reaches_live_finished_and_restores_play_label():
    window = _build_window_with_cache()
    window.next_display_frame = 20
    window.sequence = type("Seq", (), {"frame_count": 20})()
    window.pause_button = Mock()
    window.buffer_ready = True
    window._update_header_status = Mock()

    DemoWindow.next_frame(window)

    assert window.playback_state == "live_finished"
    window.pause_button.setText.assert_called_once_with(UI_TEXT["reset_button"])
    window._update_header_status.assert_called_once_with("播放结束")


def test_advance_cached_playback_uses_cached_frames_before_live_playback():
    window = _build_window_with_cache()
    window.playback_state = "cached_playing"
    window.replay_cursor = 2
    window.timer.active = False

    advanced = DemoWindow._advance_cached_playback(window)

    assert advanced is True
    assert window.replay_cursor == 3
    window._show_cached_frame.assert_called_once_with(2)


def test_advance_cached_playback_clears_cursor_when_replay_is_exhausted():
    window = _build_window_with_cache()
    window.replay_cursor = 10

    advanced = DemoWindow._advance_cached_playback(window)

    assert advanced is False
    assert window.replay_cursor is None


def test_next_frame_advances_cached_replay_before_live_buffer_ready_gate():
    window = _build_window_with_cache()
    window.playback_state = "cached_playing"
    window.replay_cursor = 2
    window.buffer_ready = False
    window.next_display_frame = 8
    window.latest_outputs = {}
    window.result_buffer_full = {}
    window.result_buffer_baseline = {}
    window.compare_requested = False
    window.baseline_failed = False
    window.logger = Mock()
    window.render_current_frame = Mock()
    window._maybe_request_more_batches = Mock()

    DemoWindow.next_frame(window)

    assert window.frame_idx == 2
    assert window.replay_cursor == 3
    assert window.playback_state == "cached_playing"


def test_preview_mode_skips_refill_requests():
    window = DemoWindow.__new__(DemoWindow)
    window.playback_state = "timeline_preview"
    window.result_buffer_full = {}
    window.result_buffer_baseline = {}
    window.sessions = {}
    window.fetch_workers = {}
    window.compare_requested = False
    window.baseline_failed = False
    window.next_display_frame = 4
    window.buffer_low_watermark = 8
    window._start_batch_fetch_worker = Mock()

    DemoWindow._maybe_request_more_batches(window)

    window._start_batch_fetch_worker.assert_not_called()


def test_build_gt_compare_snapshot_returns_gt_iou_and_marker_for_dataset_init():
    window = DemoWindow.__new__(DemoWindow)
    window.sequence = type("Seq", (), {"ground_truth_boxes": [[0.0, 0.0, 10.0, 10.0]]})()
    window.frame_idx = 0
    window.gt_compare_enabled = True
    window.difference_iou_threshold = 0.2

    snapshot = DemoWindow._build_gt_compare_snapshot(
        window,
        {"bbox": [0.0, 0.0, 10.0, 10.0]},
        {"bbox": [7.5, 0.0, 10.0, 10.0]},
    )

    assert snapshot["gt_bbox"] == [0.0, 0.0, 10.0, 10.0]
    assert snapshot["marker"] == TimelineMarker.FULL_ADVANTAGE
    assert snapshot["iou_full"] == 1.0
    assert round(snapshot["iou_baseline"], 3) == 0.143
    assert round(snapshot["delta_iou"], 3) == 0.857


def test_build_gt_compare_snapshot_returns_empty_payload_when_gt_disabled():
    window = DemoWindow.__new__(DemoWindow)
    window.sequence = type("Seq", (), {"ground_truth_boxes": [[0.0, 0.0, 10.0, 10.0]]})()
    window.frame_idx = 0
    window.gt_compare_enabled = False
    window.difference_iou_threshold = 0.2

    snapshot = DemoWindow._build_gt_compare_snapshot(
        window,
        {"bbox": [0.0, 0.0, 10.0, 10.0]},
        {"bbox": [7.5, 0.0, 10.0, 10.0]},
    )

    assert snapshot == {
        "gt_bbox": None,
        "iou_full": None,
        "iou_baseline": None,
        "delta_iou": None,
        "marker": TimelineMarker.NEUTRAL,
    }


def test_build_gt_compare_snapshot_classifies_missing_baseline_bbox_as_zero_iou():
    window = DemoWindow.__new__(DemoWindow)
    window.sequence = type("Seq", (), {"ground_truth_boxes": [[0.0, 0.0, 10.0, 10.0]]})()
    window.frame_idx = 0
    window.gt_compare_enabled = True
    window.difference_iou_threshold = 0.2

    snapshot = DemoWindow._build_gt_compare_snapshot(
        window,
        {"bbox": [0.0, 0.0, 10.0, 10.0]},
        {"bbox": None},
    )

    assert snapshot["gt_bbox"] == [0.0, 0.0, 10.0, 10.0]
    assert snapshot["iou_full"] == 1.0
    assert snapshot["iou_baseline"] == 0.0
    assert snapshot["delta_iou"] == 1.0
    assert snapshot["marker"] == TimelineMarker.FULL_ADVANTAGE


def test_cache_rendered_frame_stores_iou_metadata_for_replay():
    window = DemoWindow.__new__(DemoWindow)
    window.playback_cache = PlaybackCache()
    window.timeline = Mock()
    window.sequence = type(
        "Seq",
        (),
        {
            "seq_name": "demo-seq",
            "frame_count": 10,
        },
    )()
    window.frame_idx = 0
    window.gate_checkbox = Mock()
    window.gate_checkbox.isChecked.return_value = True
    window.gt_compare_enabled = True

    compare_snapshot = {
        "gt_bbox": [0.0, 0.0, 10.0, 10.0],
        "iou_full": 1.0,
        "iou_baseline": 0.14285714285714285,
        "delta_iou": 0.8571428571428572,
        "marker": TimelineMarker.FULL_ADVANTAGE,
    }

    DemoWindow._cache_rendered_frame(
        window,
        _solid_frame((255, 0, 0)),
        _solid_frame((0, 255, 0)),
        {"bbox": [0.0, 0.0, 10.0, 10.0], "best_score": 0.95, "gate_weights": [0.7, 0.3]},
        {"bbox": [7.5, 0.0, 10.0, 10.0], "best_score": 0.45},
        "Running",
        "Running",
        compare_snapshot,
    )

    entry = window.playback_cache.get_entry(0)

    assert entry.marker == TimelineMarker.FULL_ADVANTAGE
    assert entry.iou_full == 1.0
    assert round(entry.iou_baseline, 3) == 0.143
    assert round(entry.delta_iou, 3) == 0.857
    assert entry.full_info["iou"] == 1.0
    assert round(entry.baseline_info["iou"], 3) == 0.143


def test_cache_rendered_frame_updates_timeline_marker_from_ground_truth():
    window = DemoWindow.__new__(DemoWindow)
    window.playback_cache = PlaybackCache()
    window.timeline = Mock()
    window.sequence = type(
        "Seq",
        (),
        {
            "seq_name": "demo-seq",
            "frame_count": 10,
            "ground_truth_boxes": [[0.0, 0.0, 10.0, 10.0]],
            "ground_truth_source": "visible.txt",
        },
    )()
    window.frame_idx = 0
    window.compare_requested = True
    window.baseline_failed = False
    window.difference_iou_threshold = 0.2
    window.gate_checkbox = Mock()
    window.gate_checkbox.isChecked.return_value = True

    DemoWindow._cache_rendered_frame(
        window,
        _solid_frame((255, 0, 0)),
        _solid_frame((0, 255, 0)),
        {"bbox": [0.0, 0.0, 10.0, 10.0], "best_score": 0.95, "gate_weights": [0.7, 0.3]},
        {"bbox": [7.5, 0.0, 10.0, 10.0], "best_score": 0.45},
        "Running",
        "Running",
    )

    entry = window.playback_cache.get_entry(0)

    assert entry.marker == TimelineMarker.FULL_ADVANTAGE
    assert round(entry.delta_iou, 3) == 0.857
    assert entry.iou_full == 1.0
    assert round(entry.iou_baseline, 3) == 0.143
    window.timeline.set_cached_range.assert_called_once_with(0, 0)
    window.timeline.set_marker_map.assert_called_once()


def test_cache_rendered_frame_skips_gt_marker_generation_when_gt_compare_disabled():
    window = DemoWindow.__new__(DemoWindow)
    window.playback_cache = PlaybackCache()
    window.timeline = Mock()
    window.sequence = type(
        "Seq",
        (),
        {
            "seq_name": "demo-seq",
            "frame_count": 10,
            "ground_truth_boxes": [[0.0, 0.0, 10.0, 10.0]],
            "ground_truth_source": "visible.txt",
        },
    )()
    window.frame_idx = 0
    window.compare_requested = True
    window.baseline_failed = False
    window.difference_iou_threshold = 0.2
    window.gate_checkbox = Mock()
    window.gate_checkbox.isChecked.return_value = True
    window.gt_compare_enabled = False

    DemoWindow._cache_rendered_frame(
        window,
        _solid_frame((255, 0, 0)),
        _solid_frame((0, 255, 0)),
        {"bbox": [0.0, 0.0, 10.0, 10.0], "best_score": 0.95, "gate_weights": [0.7, 0.3]},
        {"bbox": [7.5, 0.0, 10.0, 10.0], "best_score": 0.45},
        "Running",
        "Running",
    )

    entry = window.playback_cache.get_entry(0)

    assert entry.marker == TimelineMarker.NEUTRAL
    assert entry.iou_full is None
    assert entry.iou_baseline is None
    assert entry.delta_iou is None
    window.timeline.set_cached_range.assert_called_once_with(0, 0)
    window.timeline.set_marker_map.assert_called_once_with({})


@pytest.mark.parametrize(
    ("ground_truth_boxes", "frame_idx"),
    [
        (None, 0),
        ([[0.0, 0.0, 10.0, 10.0]], 3),
    ],
)
def test_cache_rendered_frame_keeps_neutral_marker_when_gt_unavailable(ground_truth_boxes, frame_idx):
    window = DemoWindow.__new__(DemoWindow)
    window.playback_cache = PlaybackCache()
    window.timeline = Mock()
    window.sequence = type(
        "Seq",
        (),
        {
            "seq_name": "demo-seq",
            "frame_count": 10,
            "ground_truth_boxes": ground_truth_boxes,
            "ground_truth_source": "visible.txt",
        },
    )()
    window.frame_idx = frame_idx
    window.compare_requested = True
    window.baseline_failed = False
    window.difference_iou_threshold = 0.2
    window.gate_checkbox = Mock()
    window.gate_checkbox.isChecked.return_value = True
    window.gt_compare_enabled = True

    DemoWindow._cache_rendered_frame(
        window,
        _solid_frame((255, 0, 0)),
        _solid_frame((0, 255, 0)),
        {"bbox": [0.0, 0.0, 10.0, 10.0], "best_score": 0.95, "gate_weights": [0.7, 0.3]},
        {"bbox": [7.5, 0.0, 10.0, 10.0], "best_score": 0.45},
        "Running",
        "Running",
    )

    entry = window.playback_cache.get_entry(frame_idx)

    assert entry.marker == TimelineMarker.NEUTRAL
    assert entry.iou_full is None
    assert entry.iou_baseline is None
    assert entry.delta_iou is None
    window.timeline.set_marker_map.assert_called_once_with({frame_idx: TimelineMarker.NEUTRAL})


def test_show_cached_frame_renders_from_playback_cache():
    window = DemoWindow.__new__(DemoWindow)
    window.playback_cache = PlaybackCache()
    window.full_panel = Mock()
    window.base_panel = Mock()
    window.full_info = Mock()
    window.base_info = Mock()
    window.timeline = Mock()
    window.frame_idx = 0
    window.compare_requested = True
    window.baseline_failed = False
    window.score_checkbox = Mock()
    window.score_checkbox.isChecked.return_value = False

    window.playback_cache.store_frame(
        4,
        _solid_frame((255, 0, 0)),
        _solid_frame((0, 255, 0)),
        {
            "sequence_name": "demo-seq",
            "frame_text": "4/9",
            "score": 0.9,
            "status": "Running",
            "gate_weights": [0.6, 0.4],
            "gate_enabled": True,
            "iou": 0.9,
        },
        {
            "sequence_name": "demo-seq",
            "frame_text": "4/9",
            "score": 0.7,
            "status": "Running",
            "gate_weights": None,
            "gate_enabled": False,
            "iou": 0.7,
        },
        TimelineMarker.FULL_ADVANTAGE,
        0.9,
        0.7,
        0.2,
    )

    DemoWindow._show_cached_frame(window, 4)

    full_frame = window.full_panel.set_frame.call_args.args[0]
    baseline_frame = window.base_panel.set_frame.call_args.args[0]

    assert window.frame_idx == 4
    assert full_frame.shape == (18, 24, 3)
    assert baseline_frame.shape == (18, 24, 3)
    assert full_frame[:, :, 0].mean() > full_frame[:, :, 1].mean()
    assert baseline_frame[:, :, 1].mean() > baseline_frame[:, :, 0].mean()
    window.full_info.update_info.assert_called_once_with(
        "demo-seq",
        "4/9",
        0.9,
        "Running",
        [0.6, 0.4],
        True,
        0.9,
    )
    window.base_info.update_info.assert_called_once_with(
        "demo-seq",
        "4/9",
        0.7,
        "Running",
        None,
        False,
        0.7,
    )
    window.timeline.setValue.assert_called_once_with(4)


def test_show_cached_frame_replays_cached_iou_values():
    window = DemoWindow.__new__(DemoWindow)
    window.playback_cache = PlaybackCache()
    window.full_panel = Mock()
    window.base_panel = Mock()
    window.full_info = Mock()
    window.base_info = Mock()
    window.timeline = Mock()
    window.frame_idx = 0
    window.compare_requested = True
    window.baseline_failed = False
    window.score_checkbox = Mock()
    window.score_checkbox.isChecked.return_value = False

    window.playback_cache.store_frame(
        1,
        _solid_frame((255, 0, 0)),
        _solid_frame((0, 255, 0)),
        {
            "sequence_name": "demo-seq",
            "frame_text": "1/9",
            "score": 0.95,
            "status": "Running",
            "gate_weights": [0.7, 0.3],
            "gate_enabled": True,
            "iou": 0.9,
        },
        {
            "sequence_name": "demo-seq",
            "frame_text": "1/9",
            "score": 0.55,
            "status": "Running",
            "gate_weights": None,
            "gate_enabled": False,
            "iou": 0.7,
        },
        TimelineMarker.FULL_ADVANTAGE,
        0.9,
        0.7,
        0.2,
    )

    DemoWindow._show_cached_frame(window, 1)

    assert window.full_info.update_info.call_args.args[6] == 0.9
    assert window.base_info.update_info.call_args.args[6] == 0.7


def test_render_current_frame_draws_gt_overlay_and_passes_iou_to_panels():
    window = _build_runtime_render_window(init_mode="dataset_init", gt_compare_enabled=True)

    with patch("demo.demo_app.read_rgb", side_effect=[_solid_frame((1, 2, 3)), _solid_frame((4, 5, 6))]), patch(
        "demo.demo_app.concat_modalities", return_value=_solid_frame((7, 8, 9))
    ), patch("demo.demo_app.draw_bbox_overlays", side_effect=lambda frame, *_args: frame.copy()) as draw_overlays:
        DemoWindow.render_current_frame(window)

    full_overlays = draw_overlays.call_args_list[0].args[1]
    baseline_overlays = draw_overlays.call_args_list[1].args[1]

    assert [overlay["label"] for overlay in full_overlays] == ["GT", "Full"]
    assert [overlay["label"] for overlay in baseline_overlays] == ["GT", "Base"]
    assert window.full_info.update_info.call_args.args[6] == 1.0
    assert round(window.base_info.update_info.call_args.args[6], 3) == 0.143


def test_render_current_frame_skips_gt_overlay_and_iou_in_manual_mode():
    window = _build_runtime_render_window(init_mode="manual_roi", gt_compare_enabled=False)

    with patch("demo.demo_app.read_rgb", side_effect=[_solid_frame((1, 2, 3)), _solid_frame((4, 5, 6))]), patch(
        "demo.demo_app.concat_modalities", return_value=_solid_frame((7, 8, 9))
    ), patch("demo.demo_app.draw_bbox_overlays", side_effect=lambda frame, *_args: frame.copy()) as draw_overlays:
        DemoWindow.render_current_frame(window)

    full_overlays = draw_overlays.call_args_list[0].args[1]
    baseline_overlays = draw_overlays.call_args_list[1].args[1]

    assert [overlay["label"] for overlay in full_overlays] == ["Full"]
    assert [overlay["label"] for overlay in baseline_overlays] == ["Base"]
    assert window.full_info.update_info.call_args.args[6] is None
    assert window.base_info.update_info.call_args.args[6] is None


def test_render_current_frame_caches_baseline_replay_data_when_panel_hidden():
    window = _build_runtime_render_window(init_mode="dataset_init", gt_compare_enabled=True)
    window.base_panel.isVisible.return_value = False

    with patch("demo.demo_app.read_rgb", side_effect=[_solid_frame((1, 2, 3)), _solid_frame((4, 5, 6))]), patch(
        "demo.demo_app.concat_modalities", return_value=_solid_frame((7, 8, 9))
    ), patch("demo.demo_app.draw_bbox_overlays", side_effect=lambda frame, *_args: frame.copy()) as draw_overlays:
        DemoWindow.render_current_frame(window)

    entry = window.playback_cache.get_entry(0)
    full_overlays = draw_overlays.call_args_list[0].args[1]
    baseline_overlays = draw_overlays.call_args_list[1].args[1]

    assert [overlay["label"] for overlay in full_overlays] == ["GT", "Full"]
    assert [overlay["label"] for overlay in baseline_overlays] == ["GT", "Base"]
    window.base_panel.set_frame.assert_not_called()
    assert entry.baseline_info is not None
    assert round(entry.baseline_info["iou"], 3) == 0.143
    assert entry.iou_full == 1.0
    assert round(entry.iou_baseline, 3) == 0.143


def test_start_demo_dataset_init_uses_sequence_initial_bbox_without_roi_dialog():
    window = _build_start_window("dataset_init")
    sequence = SimpleNamespace(
        seq_name="demo-seq",
        visible_frames=["visible.jpg"],
        infrared_frames=["infrared.jpg"],
        initial_bbox=[1.0, 2.0, 3.0, 4.0],
        initial_bbox_error=None,
    )
    window.resolver.resolve.return_value = sequence

    with patch("demo.demo_app.RoiSelectorDialog") as selector_cls:
        DemoWindow.start_demo(window)

    selector_cls.assert_not_called()
    assert window.current_bbox == [1.0, 2.0, 3.0, 4.0]
    assert window.init_mode == "dataset_init"
    assert window.gt_compare_enabled is True
    window._start_startup_worker.assert_called_once_with("demo-seq", [1.0, 2.0, 3.0, 4.0])


def test_start_demo_manual_roi_uses_selector_and_disables_gt_compare():
    window = _build_start_window("manual_roi")
    sequence = SimpleNamespace(
        seq_name="demo-seq",
        visible_frames=["visible.jpg"],
        infrared_frames=["infrared.jpg"],
        initial_bbox=None,
        initial_bbox_error=None,
    )
    window.resolver.resolve.return_value = sequence

    class FakeSelector:
        Accepted = 1

        def __init__(self, pixmap):
            self.pixmap = pixmap

        def exec_(self):
            return self.Accepted

        def get_bbox(self):
            return [9, 8, 7, 6]

    with patch("demo.demo_app.read_rgb", side_effect=[_solid_frame((1, 2, 3)), _solid_frame((4, 5, 6))]), patch(
        "demo.demo_app.concat_modalities", return_value=_solid_frame((7, 8, 9))
    ), patch("demo.demo_app.to_qpixmap", return_value=object()), patch("demo.demo_app.RoiSelectorDialog", FakeSelector):
        DemoWindow.start_demo(window)

    assert window.current_bbox == [9, 8, 7, 6]
    assert window.init_mode == "manual_roi"
    assert window.gt_compare_enabled is False
    window._start_startup_worker.assert_called_once_with("demo-seq", [9, 8, 7, 6])


def test_start_demo_dataset_init_reports_missing_init_bbox_without_roi_fallback():
    window = _build_start_window("dataset_init")
    sequence = SimpleNamespace(
        seq_name="demo-seq",
        visible_frames=["visible.jpg"],
        infrared_frames=["infrared.jpg"],
        initial_bbox=None,
        initial_bbox_error=None,
    )
    window.resolver.resolve.return_value = sequence

    with patch("demo.demo_app.QMessageBox.critical") as critical, patch("demo.demo_app.RoiSelectorDialog") as selector_cls:
        DemoWindow.start_demo(window)

    selector_cls.assert_not_called()
    critical.assert_called_once()
    window._start_startup_worker.assert_not_called()


def test_reset_demo_reseeds_gt_compare_flag_from_selected_manual_mode():
    window = DemoWindow.__new__(DemoWindow)
    window.timer = FakeTimer(active=False)
    window.startup_worker = None
    window.fetch_workers = {}
    window.sessions = {}
    window.remote = Mock()
    window.logger = Mock()
    window.sequence = object()
    window.current_bbox = [1, 2, 3, 4]
    window.latest_outputs = {"full_gafm": {"bbox": [1, 2, 3, 4]}}
    window.compare_checkbox = Mock()
    window.compare_checkbox.isChecked.return_value = True
    window.init_mode_combo = Mock()
    window.init_mode_combo.currentData.return_value = "manual_roi"
    window.baseline_failed = False
    window.baseline_error = ""
    window.playback_state = "cached_playing"
    window.replay_cursor = 3
    window.playback_cache = PlaybackCache()
    window.result_buffer_full = {}
    window.result_buffer_baseline = {}
    window.next_fetch_frame_full = 1
    window.next_fetch_frame_baseline = 1
    window.next_display_frame = 1
    window.buffer_ready = False
    window.curve_widget = Mock()
    window.score_trend = Mock()
    window.timeline = Mock()
    window.full_panel = SimpleNamespace(image_label=Mock())
    window.base_panel = SimpleNamespace(image_label=Mock())
    window.full_info = Mock()
    window.base_info = Mock()
    window.gate_checkbox = Mock()
    window.gate_checkbox.isChecked.return_value = True
    window.score_checkbox = Mock()
    window.score_checkbox.isChecked.return_value = False
    window._set_start_controls_enabled = Mock()
    window.client_cfg = {"health_check_interval_ms": 3000}
    window.health_timer = Mock()
    window.init_mode = "dataset_init"
    window.gt_compare_enabled = True

    DemoWindow.reset_demo(window, keep_status=True)

    assert window.__dict__["init_mode"] == "manual_roi"
    assert window.gt_compare_enabled is False
    window.timeline.clear.assert_called_once()


def test_start_demo_dataset_init_surfaces_initial_bbox_error_without_marking_server_disconnected():
    window = _build_start_window("dataset_init")
    sequence = SimpleNamespace(
        seq_name="demo-seq",
        visible_frames=["visible.jpg"],
        infrared_frames=["infrared.jpg"],
        initial_bbox=None,
        initial_bbox_error="Malformed initial bbox row in init.txt at line 1",
    )
    window.resolver.resolve.return_value = sequence

    with patch("demo.demo_app.QMessageBox.critical") as critical, patch("demo.demo_app.RoiSelectorDialog") as selector_cls:
        DemoWindow.start_demo(window)

    selector_cls.assert_not_called()
    critical.assert_called_once_with(window, "演示错误", "Malformed initial bbox row in init.txt at line 1")
    assert window.server_connected is True
    window._start_startup_worker.assert_not_called()


def test_start_demo_manual_roi_cancel_exits_without_error_or_worker_start():
    window = _build_start_window("manual_roi")
    sequence = SimpleNamespace(
        seq_name="demo-seq",
        visible_frames=["visible.jpg"],
        infrared_frames=["infrared.jpg"],
        initial_bbox=None,
        initial_bbox_error=None,
    )
    window.resolver.resolve.return_value = sequence

    class FakeSelector:
        Accepted = 1

        def __init__(self, pixmap):
            self.pixmap = pixmap

        def exec_(self):
            return 0

    with patch("demo.demo_app.read_rgb", side_effect=[_solid_frame((1, 2, 3)), _solid_frame((4, 5, 6))]), patch(
        "demo.demo_app.concat_modalities", return_value=_solid_frame((7, 8, 9))
    ), patch("demo.demo_app.to_qpixmap", return_value=object()), patch(
        "demo.demo_app.RoiSelectorDialog", FakeSelector
    ), patch("demo.demo_app.QMessageBox.critical") as critical:
        DemoWindow.start_demo(window)

    critical.assert_not_called()
    assert window.server_connected is True
    window.reset_demo.assert_not_called()
    window._start_startup_worker.assert_not_called()


def test_handle_startup_ready_manual_roi_first_render_suppresses_gt_markers():
    window = _build_runtime_render_window(init_mode="manual_roi", gt_compare_enabled=False)
    payload = {
        "sessions": {"full_gafm": "full-session", "baseline": "base-session"},
        "bbox": [1.0, 2.0, 3.0, 4.0],
        "baseline_failed": False,
        "baseline_error": "",
    }

    with patch("demo.demo_app.read_rgb", side_effect=[_solid_frame((1, 2, 3)), _solid_frame((4, 5, 6))]), patch(
        "demo.demo_app.concat_modalities", return_value=_solid_frame((7, 8, 9))
    ), patch("demo.demo_app.draw_bbox_overlays", side_effect=lambda frame, *_args: frame.copy()):
        DemoWindow._handle_startup_ready(window, payload)

    entry = window.playback_cache.get_entry(0)

    assert window.gt_compare_enabled is False
    assert window.playback_state == "live_paused"
    assert entry.marker == TimelineMarker.NEUTRAL
    assert entry.delta_iou is None
    window.timeline.clear.assert_called_once()
    window.timeline.set_marker_map.assert_called_once_with({})
    window._prime_initial_batches.assert_called_once()


def test_reset_demo_clears_dataset_markers_before_manual_roi_run():
    sequence = SimpleNamespace(
        seq_name="demo-seq",
        visible_frames=["visible.jpg"],
        infrared_frames=["infrared.jpg"],
        frame_count=1,
        ground_truth_boxes=[[0.0, 0.0, 10.0, 10.0]],
    )
    window = _build_runtime_render_window(
        init_mode="dataset_init",
        gt_compare_enabled=True,
        sequence=sequence,
    )

    with patch("demo.demo_app.read_rgb", side_effect=[_solid_frame((1, 2, 3)), _solid_frame((4, 5, 6))]), patch(
        "demo.demo_app.concat_modalities", return_value=_solid_frame((7, 8, 9))
    ), patch("demo.demo_app.draw_bbox_overlays", side_effect=lambda frame, *_args: frame.copy()):
        DemoWindow.render_current_frame(window)

    assert window.playback_cache.get_entry(0).marker == TimelineMarker.FULL_ADVANTAGE

    window.init_mode_combo.currentData.return_value = "manual_roi"
    DemoWindow.reset_demo(window, keep_status=True)

    assert window.gt_compare_enabled is False
    assert window.playback_cache.cached_range() is None

    window.timeline.reset_mock()
    window.sequence = sequence
    window.current_bbox = [1.0, 2.0, 3.0, 4.0]
    window.frame_idx = 0
    window.latest_outputs = {
        "full_gafm": {"bbox": [0.0, 0.0, 10.0, 10.0], "best_score": 0.95, "gate_weights": [0.7, 0.3]},
        "baseline": {"bbox": [7.5, 0.0, 10.0, 10.0], "best_score": 0.45},
    }
    window.server_connected = True
    window.buffer_ready = True

    with patch("demo.demo_app.read_rgb", side_effect=[_solid_frame((1, 2, 3)), _solid_frame((4, 5, 6))]), patch(
        "demo.demo_app.concat_modalities", return_value=_solid_frame((7, 8, 9))
    ), patch("demo.demo_app.draw_bbox_overlays", side_effect=lambda frame, *_args: frame.copy()):
        DemoWindow.render_current_frame(window)

    entry = window.playback_cache.get_entry(0)

    assert entry.marker == TimelineMarker.NEUTRAL
    assert entry.delta_iou is None
    window.timeline.set_marker_map.assert_called_once_with({})


@pytest.mark.parametrize("current_data", [None, "bogus"])
def test_selected_init_mode_falls_back_to_dataset_init_for_none_or_invalid(current_data):
    window = DemoWindow.__new__(DemoWindow)
    window.init_mode_combo = Mock()
    window.init_mode_combo.currentData.return_value = current_data

    assert DemoWindow._selected_init_mode(window) == "dataset_init"


def test_set_start_controls_enabled_toggles_init_mode_combo():
    window = DemoWindow.__new__(DemoWindow)
    window.start_button = Mock()
    window.sequence_combo = Mock()
    window.init_mode_combo = Mock()
    window.compare_checkbox = Mock()
    window.score_checkbox = Mock()
    window.connect_button = Mock()
    window.retry_button = Mock()

    DemoWindow._set_start_controls_enabled(window, False)

    window.init_mode_combo.setEnabled.assert_called_once_with(False)
