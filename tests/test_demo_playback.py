from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.config_loader import ConfigError, load_client_config
from demo.demo_app import DemoWindow
from demo.playback_cache import PlaybackCache, TimelineMarker, classify_difference_marker, compute_iou_xywh
from demo.sequence_loader import SequenceResolver
from demo.widgets import PlaybackTimeline, VideoPanel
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


def test_playback_cache_clamps_to_nearest_cached_frame():
    cache = PlaybackCache(jpeg_quality=90)

    cache.store_frame(
        3,
        full_frame=_solid_frame((255, 0, 0)),
        baseline_frame=_solid_frame((0, 255, 0)),
        full_info={},
        baseline_info={},
        marker=TimelineMarker.NEUTRAL,
    )
    cache.store_frame(
        8,
        full_frame=_solid_frame((0, 0, 255)),
        baseline_frame=_solid_frame((255, 255, 0)),
        full_info={},
        baseline_info={},
        marker=TimelineMarker.BASELINE_ADVANTAGE,
    )

    assert cache.nearest_cached_frame(0) == 3
    assert cache.nearest_cached_frame(7) == 8
    assert cache.nearest_cached_frame(99) == 8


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
