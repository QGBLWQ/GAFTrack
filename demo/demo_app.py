from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from demo.config_loader import load_client_config
from demo.playback_cache import PlaybackCache, TimelineMarker, classify_difference_marker, compute_iou_xywh
from demo.remote_client import RemoteClient
from demo.roi_selector import RoiSelectorDialog
from demo.runtime_log import DemoRuntimeLogger
from demo.sequence_loader import SequenceResolver
from demo.server_launcher import ServerLauncher
from demo.widgets import (
    GateCurveWidget,
    InfoPanel,
    PlaybackTimeline,
    ScoreTrendWidget,
    VideoPanel,
    concat_modalities,
    draw_bbox_overlays,
    read_rgb,
    to_qpixmap,
)
from demo.workers import BatchFetchWorker, StartupWorker


MODEL_COLORS = {
    "full_gafm": (0, 255, 128),
    "baseline": (255, 80, 80),
}
GT_COLOR = (255, 255, 255)

INIT_MODE_DATASET = "dataset_init"
INIT_MODE_MANUAL = "manual_roi"

UI_TEXT = {
    "window_title": "GAFTrack 跟踪演示系统",
    "play_button": "播放",
    "pause_button": "暂停",
    "reset_button": "重置",
    "compare_checkbox": "对比模式",
    "gate_checkbox": "显示门控",
    "curve_checkbox": "显示曲线",
    "score_checkbox": "分数趋势",
    "sequence_label": "序列",
    "sequence_status": "序列：",
    "frame_status": "帧号：",
    "server_status_unknown": "服务器：未知",
    "server_status_connected": "服务器：已连接",
    "server_status_disconnected": "服务器：未连接",
    "hint_connect_ssh": "如未连接，请先建立 SSH 隧道",
    "hint_connected": "连接正常，可直接启动演示",
    "full_panel_title": "完整 GAFM",
    "baseline_panel_title": "基线模型",
    "full_info_title": "完整 GAFM 信息",
    "baseline_info_title": "基线模型信息",
    "no_frame": "暂无画面",
    "no_sequence_selected": "未选择序列",
    "demo_error_title": "演示错误",
    "track_error_title": "跟踪错误",
    "server_warning_title": "服务器未连接",
    "server_connected_message": "服务器连接成功",
    "server_baseline_failed_prefix": "基线模型初始化失败：",
    "playback_finished": "播放结束",
    "argparse_description": "启动本地 PyQt5 演示程序",
}


def build_startup_status_text(stage: str) -> str:
    labels = {
        "idle": "空闲",
        "health": "Connecting to server",
        "full_init": "Initializing full model",
        "baseline_init": "Initializing baseline model",
        "ready": "Running",
        "error": "错误",
        "buffering": "Buffering",
        "refill": "Refilling buffer",
    }
    return labels.get(stage, "Processing")


def build_compare_runtime_state(compare_requested: bool, baseline_failed: bool) -> dict:
    if compare_requested:
        return {
            "show_baseline_panel": True,
            "mode_label": "对比模式",
            "baseline_status": "初始化失败" if baseline_failed else "运行中",
        }
    return {
        "show_baseline_panel": False,
        "mode_label": "单模型",
        "baseline_status": "未启用",
    }


def build_initial_render_state(init_bbox, compare_requested: bool, baseline_failed: bool) -> dict:
    compare_state = build_compare_runtime_state(compare_requested, baseline_failed)
    return {
        "compare_state": compare_state,
        "full_bbox": init_bbox,
        "baseline_bbox": init_bbox,
    }


def compute_initial_buffer_target_frames(display_fps: int, initial_buffer_seconds: float) -> int:
    return max(1, int(display_fps * initial_buffer_seconds))


def build_timer_interval_ms(display_fps: int) -> int:
    return max(1, int(1000 / max(1, display_fps)))


def compare_frame_is_ready(frame_idx: int, full_buffer: dict, baseline_buffer: dict) -> bool:
    return frame_idx in full_buffer and frame_idx in baseline_buffer


class DemoWindow(QMainWindow):
    def __init__(self, client_cfg):
        super().__init__()
        self.client_cfg = client_cfg["client"]
        self.setWindowTitle(UI_TEXT["window_title"])
        self.remote = RemoteClient(self.client_cfg["api_base_url"], self.client_cfg.get("ssh_tunnel"))
        self.launcher = ServerLauncher(self.client_cfg)
        self.resolver = SequenceResolver(self.client_cfg["dataset_root"])
        self.log_path = str((Path(__file__).resolve().parents[1] / "debug_output" / "demo_runtime.log").resolve())
        self.logger = DemoRuntimeLogger(self.log_path)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.next_frame)
        self.health_timer = QTimer(self)
        self.health_timer.timeout.connect(self.check_server_health)
        self.sequence = None
        self.frame_idx = 0
        self.sessions: Dict[str, str] = {}
        self.current_bbox = None
        self.latest_outputs: Dict[str, dict] = {}
        self.startup_worker = None
        self.fetch_workers: Dict[str, BatchFetchWorker] = {}
        self.server_connected = False
        self.compare_requested = bool(self.client_cfg["compare_mode"])
        self.baseline_failed = False
        self.baseline_error = ""

        self.display_fps = int(self.client_cfg["display_fps"])
        self.difference_iou_threshold = float(self.client_cfg["difference_iou_threshold"])
        self.batch_size = int(self.client_cfg["batch_size"])
        self.buffer_low_watermark = int(self.client_cfg["buffer_low_watermark"])
        self.buffer_high_watermark = int(self.client_cfg["buffer_high_watermark"])
        self.playback_cache = PlaybackCache()
        self.init_mode = INIT_MODE_DATASET
        self.gt_compare_enabled = True
        self.playback_state = "live_paused"
        self.replay_cursor: int | None = None
        self.initial_buffer_target = min(
            self.batch_size,
            compute_initial_buffer_target_frames(
                self.display_fps,
                float(self.client_cfg["initial_buffer_seconds"]),
            ),
        )
        self.result_buffer_full: Dict[int, dict] = {}
        self.result_buffer_baseline: Dict[int, dict] = {}
        self.next_fetch_frame_full = 1
        self.next_fetch_frame_baseline = 1
        self.next_display_frame = 1
        self.buffer_ready = False

        central = QWidget()
        self.setCentralWidget(central)
        self.setStyleSheet("""
            QMainWindow { background: #1a1a1a; }
            QStatusBar { background: #252525; color: #cccccc; font-size: 12pt; }
            QCheckBox { color: #e0e0e0; font-size: 12pt; }
            QComboBox { background: #333; color: #e0e0e0; font-size: 12pt; }
            QPushButton { background: #3a3a3a; color: #e0e0e0; border: 1px solid #555;
                          border-radius: 4px; padding: 4px 12px; font-size: 12pt; }
            QPushButton:hover { background: #4a4a4a; }
            QPushButton:disabled { background: #2a2a2a; color: #666; }
            QLabel { color: #e0e0e0; }
        """)
        main_layout = QVBoxLayout(central)

        controls = QHBoxLayout()
        self.sequence_combo = QComboBox()
        sequence_names = self.resolver.list_sequences()
        self.sequence_combo.addItems(sequence_names)
        self.sequence_combo.setMinimumWidth(220)
        self.sequence_combo.setEditable(False)
        if self.client_cfg.get("default_sequence"):
            idx = self.sequence_combo.findText(self.client_cfg["default_sequence"])
            if idx >= 0:
                self.sequence_combo.setCurrentIndex(idx)
        self.init_mode_combo = QComboBox()
        self.init_mode_combo.addItem("Dataset init.txt", INIT_MODE_DATASET)
        self.init_mode_combo.addItem("Manual ROI", INIT_MODE_MANUAL)
        self.connect_button = QPushButton("连接服务器")
        self.retry_button = QPushButton("重新检测")
        self.start_button = QPushButton("开始")
        self.pause_button = QPushButton(UI_TEXT["play_button"])
        self.reset_button = QPushButton(UI_TEXT["reset_button"])
        self.compare_checkbox = QCheckBox(UI_TEXT["compare_checkbox"])
        self.compare_checkbox.setChecked(bool(self.client_cfg["compare_mode"]))
        self.gate_checkbox = QCheckBox(UI_TEXT["gate_checkbox"])
        self.gate_checkbox.setChecked(bool(self.client_cfg["show_gate_weights"]))
        self.curve_checkbox = QCheckBox(UI_TEXT["curve_checkbox"])
        self.curve_checkbox.setChecked(bool(self.client_cfg["show_gate_curve"]))
        self.score_checkbox = QCheckBox(UI_TEXT["score_checkbox"])
        self.score_checkbox.setChecked(bool(self.client_cfg.get("show_score_trend", True)))
        self.cache_checkbox = QCheckBox("本地缓存")
        self.cache_checkbox.setToolTip("Dataset init时使用预计算结果，无需GPU服务器")
        for widget in [
            QLabel(UI_TEXT["sequence_label"]), self.sequence_combo,
            QLabel("初始化模式"), self.init_mode_combo,
            self.connect_button, self.retry_button,
            self.start_button, self.pause_button, self.reset_button,
            self.compare_checkbox, self.gate_checkbox, self.curve_checkbox,
            self.score_checkbox, self.cache_checkbox,
        ]:
            controls.addWidget(widget)
        controls.addStretch(1)
        main_layout.addLayout(controls)

        status_row = QHBoxLayout()
        self.sequence_status = QLabel(UI_TEXT["sequence_status"])
        self.frame_status = QLabel(UI_TEXT["frame_status"])
        self.mode_status = QLabel("模式：对比")
        self.server_status = QLabel(UI_TEXT["server_status_unknown"])
        self.hint_label = QLabel(UI_TEXT["hint_connect_ssh"])
        for label in [self.sequence_status, self.frame_status, self.mode_status, self.server_status, self.hint_label]:
            label.setStyleSheet("font-weight: 600; padding: 4px 12px;")
            status_row.addWidget(label)
        status_row.addStretch(1)
        main_layout.addLayout(status_row)

        content_layout = QGridLayout()
        content_layout.setSpacing(4)
        self.full_panel = VideoPanel(UI_TEXT["full_panel_title"])
        self.base_panel = VideoPanel(UI_TEXT["baseline_panel_title"])
        self.full_info = InfoPanel(UI_TEXT["full_info_title"])
        self.base_info = InfoPanel(UI_TEXT["baseline_info_title"])
        self.score_trend = ScoreTrendWidget(
            max_points=int(self.client_cfg.get("score_trend_window", 300))
        )
        self.curve_widget = GateCurveWidget()
        self.timeline = PlaybackTimeline()

        content_layout.addWidget(self.full_panel, 0, 0)
        content_layout.addWidget(self.base_panel, 0, 1)
        content_layout.addWidget(self.full_info, 1, 0)
        content_layout.addWidget(self.base_info, 1, 1)
        content_layout.addWidget(self.score_trend, 2, 0, 1, 2)
        content_layout.addWidget(self.curve_widget, 3, 0, 1, 2)
        content_layout.setColumnStretch(0, 1)
        content_layout.setColumnStretch(1, 1)
        self.content_layout = content_layout
        main_layout.addLayout(content_layout)
        main_layout.addWidget(self.timeline)

        self.status = QStatusBar()
        self.setStatusBar(self.status)

        self.connect_button.clicked.connect(self._toggle_connection)
        self.retry_button.clicked.connect(self.check_server_health)
        self.start_button.clicked.connect(self.start_demo)
        self.pause_button.clicked.connect(self.pause_demo)
        self.reset_button.clicked.connect(self.reset_demo)
        self.compare_checkbox.toggled.connect(self._sync_compare_visibility)
        self.curve_checkbox.toggled.connect(self._sync_curve_visibility)
        self.score_checkbox.toggled.connect(self._sync_score_trend_visibility)
        self.cache_checkbox.toggled.connect(self._toggle_cache_mode)
        self.init_mode_combo.currentIndexChanged.connect(self._sync_cache_checkbox)
        self.timeline.scrub_started.connect(self._handle_timeline_scrub_started)
        self.timeline.preview_requested.connect(self._handle_timeline_preview)
        self.timeline.seek_committed.connect(self._handle_timeline_seek)

        self.init_mode = self._selected_init_mode()
        self.gt_compare_enabled = self.init_mode == INIT_MODE_DATASET
        self._sync_compare_visibility(self.compare_checkbox.isChecked())
        self._sync_curve_visibility(self.curve_checkbox.isChecked())
        self._sync_score_trend_visibility(self.score_checkbox.isChecked())
        self._sync_play_pause_button()
        self.status.showMessage(f"Loaded {len(sequence_names)} valid sequences")
        self._update_header_status("空闲")
        self.check_server_health(show_popup=False)
        self.health_timer.start(int(self.client_cfg.get("health_check_interval_ms", 3000)))

    def _selected_init_mode(self) -> str:
        mode = self.init_mode_combo.currentData()
        if mode in {INIT_MODE_DATASET, INIT_MODE_MANUAL}:
            return mode
        return INIT_MODE_DATASET

    def _resolve_dataset_init_bbox(self, sequence) -> list[float]:
        if getattr(sequence, "initial_bbox_error", None):
            raise RuntimeError(sequence.initial_bbox_error)
        bbox = getattr(sequence, "initial_bbox", None)
        if bbox is None:
            raise RuntimeError("Current sequence does not provide a usable init.txt startup bbox")
        return [float(value) for value in bbox]

    def _pick_manual_bbox(self, sequence) -> list[float] | None:
        visible = read_rgb(sequence.visible_frames[0])
        infrared = read_rgb(sequence.infrared_frames[0])
        first_frame = concat_modalities(visible, infrared)
        selector = RoiSelectorDialog(to_qpixmap(first_frame))
        if selector.exec_() != selector.Accepted:
            return None
        bbox = selector.get_bbox()
        if bbox is None:
            raise RuntimeError("No target selected")
        return list(bbox)

    def start_demo(self):
        try:
            seq_name = self.sequence_combo.currentText()
            if not seq_name:
                raise RuntimeError(UI_TEXT["no_sequence_selected"])
            sequence = self.resolver.resolve(seq_name)
            selected_init_mode = self._selected_init_mode()
            if selected_init_mode == INIT_MODE_DATASET:
                bbox = self._resolve_dataset_init_bbox(sequence)
            else:
                bbox = self._pick_manual_bbox(sequence)
            if bbox is None:
                return
            self.reset_demo(keep_status=True)
            self.sequence = sequence
            self.current_bbox = bbox
            self.init_mode = selected_init_mode
            self.gt_compare_enabled = selected_init_mode == INIT_MODE_DATASET
            self.compare_requested = self.compare_checkbox.isChecked()
            self.baseline_failed = False
            self.baseline_error = ""
            self.health_timer.stop()
            self._set_start_controls_enabled(False)
            self.logger.log(
                "start_clicked",
                seq_name=seq_name,
                compare_requested=self.compare_requested,
                init_mode=self.init_mode,
                gt_compare_enabled=self.gt_compare_enabled,
            )
            self._start_startup_worker(seq_name, bbox)
        except Exception as exc:
            self.logger.log("start_failed_before_worker", error=str(exc))
            QMessageBox.critical(self, UI_TEXT["demo_error_title"], str(exc))
            self._update_header_status("错误")

    def pause_demo(self):
        if self.playback_state == "live_finished":
            self.reset_demo()
            return
        if self.timer.isActive():
            self.timer.stop()
            self.playback_state = "live_paused"
            self._sync_play_pause_button()
            self._update_header_status("Paused")
        elif self.sequence is not None and self.buffer_ready:
            interval_ms = build_timer_interval_ms(self.display_fps)
            if self.replay_cursor is not None and self._has_cached_frame(self.replay_cursor):
                self.playback_state = "cached_playing"
            else:
                self.playback_state = "live_playing"
            self.timer.start(interval_ms)
            self._sync_play_pause_button()
            self._update_header_status("Running")

    def reset_demo(self, keep_status: bool = False):
        self.timer.stop()
        if self.startup_worker is not None:
            self.startup_worker.quit()
            self.startup_worker.wait()
            self.startup_worker = None
        for worker in self.fetch_workers.values():
            worker.quit()
            worker.wait()
        self.fetch_workers.clear()
        for session_id in list(self.sessions.values()):
            try:
                self.remote.close(session_id)
            except Exception as exc:
                self.logger.log("session_close_failed", session_id=session_id, error=str(exc))
        self.sessions.clear()
        self.sequence = None
        self.frame_idx = 0
        self.current_bbox = None
        self.latest_outputs = {}
        self.compare_requested = self.compare_checkbox.isChecked()
        self.init_mode = self._selected_init_mode() if hasattr(self, "init_mode_combo") else INIT_MODE_DATASET
        self.gt_compare_enabled = self.init_mode == INIT_MODE_DATASET
        self.baseline_failed = False
        self.baseline_error = ""
        self.playback_state = "live_paused"
        self.replay_cursor = None
        self.playback_cache.clear()
        self.result_buffer_full.clear()
        self.result_buffer_baseline.clear()
        self.next_fetch_frame_full = 1
        self.next_fetch_frame_baseline = 1
        self.next_display_frame = 1
        self.buffer_ready = False
        self.curve_widget.clear()
        self.score_trend.clear()
        self.timeline.clear()
        self.full_panel.image_label.setText(UI_TEXT["no_frame"])
        self.base_panel.image_label.setText(UI_TEXT["no_frame"])
        self.full_info.update_info("-", "-", None, "空闲", None, self.gate_checkbox.isChecked(), None)
        self.base_info.update_info("-", "-", None, "空闲", None, False, None)
        self._set_start_controls_enabled(True)
        self._sync_play_pause_button()
        self.health_timer.start(int(self.client_cfg.get("health_check_interval_ms", 3000)))
        if not keep_status:
            self._update_header_status("Reset")

    def next_frame(self):
        if self.sequence is None:
            return
        if self.playback_state == "cached_playing":
            if self._advance_cached_playback():
                self._update_header_status(build_startup_status_text("ready"))
                return
            self.playback_state = "live_playing"
        if not self.buffer_ready:
            return
        next_frame = self.next_display_frame
        if next_frame >= self.sequence.frame_count:
            self.timer.stop()
            self.playback_state = "live_finished"
            self._sync_play_pause_button()
            self._update_header_status("播放结束")
            return
        if next_frame not in self.result_buffer_full:
            self.timer.stop()
            self.playback_state = "live_buffering"
            self._update_header_status(build_startup_status_text("refill"))
            self.logger.log("buffer_underrun", frame_idx=next_frame, buf="full")
            self._maybe_request_more_batches()
            return
        self.frame_idx = next_frame
        # Preserve previous baseline output when baseline frame not yet ready
        prev_baseline = self.latest_outputs.get("baseline") if hasattr(self, 'latest_outputs') else None
        self.latest_outputs = {"full_gafm": self.result_buffer_full.pop(next_frame)}
        if self.compare_requested and not self.baseline_failed:
            if next_frame in self.result_buffer_baseline:
                self.latest_outputs["baseline"] = self.result_buffer_baseline.pop(next_frame)
            elif prev_baseline is not None:
                self.latest_outputs["baseline"] = prev_baseline
            else:
                self.latest_outputs["baseline"] = {"bbox": self.current_bbox}
        self.next_display_frame += 1
        try:
            self.render_current_frame()
        except Exception as exc:
            self.logger.log("render_failed", frame_idx=self.frame_idx, error=str(exc))
            self.timer.stop()
            self._update_header_status("Render Error")
            return
        self.playback_state = "live_playing"
        self._update_header_status("Running")
        self._maybe_request_more_batches()

    def _start_startup_worker(self, seq_name: str, bbox):
        self.startup_worker = StartupWorker(
            self.remote.api_base_url,
            seq_name,
            bbox,
            self.compare_requested,
            self.log_path,
            self.client_cfg.get("ssh_tunnel"),
        )
        self.startup_worker.stage_changed.connect(self._handle_startup_stage)
        self.startup_worker.startup_ready.connect(self._handle_startup_ready)
        self.startup_worker.startup_failed.connect(self._handle_startup_failed)
        self.startup_worker.finished.connect(self._clear_startup_worker)
        self._handle_startup_stage("health")
        self.startup_worker.start()

    def _start_batch_fetch_worker(self, model_key: str, session_id: str, start_frame: int):
        if model_key in self.fetch_workers:
            return
        worker = BatchFetchWorker(
            self.remote.api_base_url,
            session_id,
            start_frame,
            self.batch_size,
            model_key,
            self.log_path,
            self.sequence.seq_name if self.sequence is not None else "",
            self.client_cfg.get("ssh_tunnel"),
        )
        worker.batch_ready.connect(self._handle_batch_ready)
        worker.error_raised.connect(lambda mk, msg: self._handle_batch_error(f"[{mk}] {msg}"))
        worker.finished.connect(lambda mk=model_key: self._clear_batch_worker(mk))
        self.fetch_workers[model_key] = worker
        worker.start()

    def _handle_startup_stage(self, stage: str):
        self._update_header_status(build_startup_status_text(stage))

    def _handle_startup_ready(self, payload: dict):
        self.sessions = dict(payload["sessions"])
        self.current_bbox = payload["bbox"]
        self.frame_idx = 0
        self.latest_outputs = {}
        self.curve_widget.clear()
        self.score_trend.clear()
        self.server_connected = True
        self.baseline_failed = bool(payload.get("baseline_failed", False))
        self.baseline_error = payload.get("baseline_error", "")
        self._set_start_controls_enabled(True)
        self.next_fetch_frame_full = 1
        self.next_fetch_frame_baseline = 1
        self.next_display_frame = 1
        self.result_buffer_full.clear()
        self.result_buffer_baseline.clear()
        self.buffer_ready = False
        self.playback_state = "live_paused"
        self.replay_cursor = None
        self.playback_cache.clear()
        self.timeline.clear()
        self._sync_play_pause_button()
        self._update_header_status(build_startup_status_text("buffering"))
        self.render_current_frame()
        if self.baseline_failed:
            self.status.showMessage(f"{UI_TEXT['server_baseline_failed_prefix']}{self.baseline_error}")
        self.logger.log(
            "batch_prime",
            full_start=self.next_fetch_frame_full,
            baseline_start=self.next_fetch_frame_baseline,
            buffer_target=self.initial_buffer_target,
            compare_requested=self.compare_requested,
            baseline_failed=self.baseline_failed,
            has_baseline_session="baseline" in self.sessions,
        )
        self._prime_initial_batches()

    def _prime_initial_batches(self):
        self._start_batch_fetch_worker("full_gafm", self.sessions["full_gafm"], self.next_fetch_frame_full)
        if self.compare_requested and not self.baseline_failed and "baseline" in self.sessions:
            self._start_batch_fetch_worker("baseline", self.sessions["baseline"], self.next_fetch_frame_baseline)

    def _handle_startup_failed(self, message: str):
        self.server_connected = False
        self._set_start_controls_enabled(True)
        self._update_header_status(build_startup_status_text("error"))
        QMessageBox.critical(self, UI_TEXT["demo_error_title"], message)

    def _clear_startup_worker(self):
        self.startup_worker = None

    def _handle_batch_ready(self, model_key: str, start_frame: int, results: list):
        limit = self.sequence.frame_count if self.sequence is not None else 999999
        target_buffer = self.result_buffer_full if model_key == "full_gafm" else self.result_buffer_baseline
        for item in results:
            target_buffer[item["frame_idx"]] = item
        if results:
            next_frame = max(item["frame_idx"] for item in results) + 1
            if model_key == "full_gafm":
                self.next_fetch_frame_full = max(self.next_fetch_frame_full, next_frame)
            else:
                self.next_fetch_frame_baseline = max(self.next_fetch_frame_baseline, next_frame)
        elif start_frame >= limit:
            # Server returned 0 results and we are past end-of-sequence: stop requesting
            self.logger.log(
                "batch_eos",
                model=model_key,
                start_frame=start_frame,
                frame_count=limit,
            )
            if model_key == "full_gafm":
                self.next_fetch_frame_full = limit
            else:
                self.next_fetch_frame_baseline = limit
        self.logger.log(
            "batch_received",
            model=model_key,
            start_frame=start_frame,
            count=len(results),
            buf_full=len(self.result_buffer_full),
            buf_baseline=len(self.result_buffer_baseline),
            next_display=self.next_display_frame,
        )
        self._maybe_resume_after_buffering()
        self._maybe_start_playback()
        self._maybe_request_more_batches()

    def _handle_batch_error(self, message: str):
        self.timer.stop()
        self.logger.log("ui_batch_error", frame_idx=self.frame_idx, error=message,
                        buf_full=len(self.result_buffer_full), buf_baseline=len(self.result_buffer_baseline))
        self._update_header_status("错误")
        QMessageBox.critical(self, UI_TEXT["track_error_title"], message)

    def _clear_batch_worker(self, model_key: str):
        self.fetch_workers.pop(model_key, None)

    def _maybe_resume_after_buffering(self):
        if self.playback_state != "live_buffering":
            return
        if self.next_display_frame not in self.result_buffer_full:
            return
        interval_ms = build_timer_interval_ms(self.display_fps)
        self.timer.start(interval_ms)
        self.playback_state = "live_playing"
        self.logger.log(
            "buffer_resumed",
            frame=self.next_display_frame,
            buf_full=len(self.result_buffer_full),
            buf_baseline=len(self.result_buffer_baseline),
        )
        self._update_header_status("Running")

    def _maybe_start_playback(self):
        full_available = len(self.result_buffer_full)
        if not self.buffer_ready and full_available >= self.initial_buffer_target:
            self.buffer_ready = True
            self.logger.log(
                "buffer_ready",
                available_frames=full_available,
                compare_requested=self.compare_requested,
                baseline_frames=len(self.result_buffer_baseline),
            )
            interval_ms = build_timer_interval_ms(self.display_fps)
            self.timer.start(interval_ms)
            self.playback_state = "live_playing"
            self._sync_play_pause_button()
            self._update_header_status("Running")

    def _maybe_request_more_batches(self):
        limit = self.sequence.frame_count if self.sequence is not None else 999999
        full_available = len([idx for idx in self.result_buffer_full if idx >= self.next_display_frame])
        if (full_available < self.buffer_low_watermark and "full_gafm" in self.sessions
                and "full_gafm" not in self.fetch_workers
                and self.next_fetch_frame_full < limit):
            self.logger.log("buffer_refill_needed", model_key="full_gafm", available_frames=full_available)
            self._start_batch_fetch_worker("full_gafm", self.sessions["full_gafm"], self.next_fetch_frame_full)
        if self.compare_requested and not self.baseline_failed and "baseline" in self.sessions:
            base_available = len([idx for idx in self.result_buffer_baseline if idx >= self.next_display_frame])
            if (base_available < self.buffer_low_watermark and "baseline" not in self.fetch_workers
                    and self.next_fetch_frame_baseline < limit):
                self.logger.log("buffer_refill_needed", model_key="baseline", available_frames=base_available)
                self._start_batch_fetch_worker("baseline", self.sessions["baseline"], self.next_fetch_frame_baseline)

    def _handle_timeline_scrub_started(self, frame_idx: int):
        if self.timer.isActive():
            self.timer.stop()
        self.playback_state = "timeline_preview"
        self._sync_play_pause_button()
        self._show_cached_frame(frame_idx)
        self._update_header_status("Timeline Preview")

    def _handle_timeline_preview(self, frame_idx: int):
        if self.timer.isActive():
            self.timer.stop()
        self.playback_state = "timeline_preview"
        self._sync_play_pause_button()
        self._show_cached_frame(frame_idx)

    def _handle_timeline_seek(self, frame_idx: int):
        if self.timer.isActive():
            self.timer.stop()
        self.frame_idx = frame_idx
        self.replay_cursor = frame_idx + 1
        self.playback_state = "live_paused"
        self._sync_play_pause_button()
        self._show_cached_frame(frame_idx)
        self._update_header_status("Paused")

    def _sync_play_pause_button(self):
        pause_button = self.__dict__.get("pause_button")
        if pause_button is None:
            return
        if self.__dict__.get("playback_state") == "live_finished":
            pause_button.setText(UI_TEXT["reset_button"])
            return
        if self.timer.isActive():
            pause_button.setText(UI_TEXT["pause_button"])
        else:
            pause_button.setText(UI_TEXT["play_button"])

    def _advance_cached_playback(self) -> bool:
        if self.replay_cursor is None or not self._has_cached_frame(self.replay_cursor):
            self.replay_cursor = None
            return False
        frame_idx = self.replay_cursor
        self.frame_idx = frame_idx
        self._show_cached_frame(frame_idx)
        self.replay_cursor = frame_idx + 1
        return True

    def _has_cached_frame(self, frame_idx: int | None) -> bool:
        if frame_idx is None:
            return False
        try:
            self.playback_cache.get_entry(frame_idx)
        except KeyError:
            return False
        return True

    def _build_gt_compare_snapshot(self, full_output: dict, baseline_output: dict | None) -> dict:
        snapshot = {
            "gt_bbox": None,
            "iou_full": None,
            "iou_baseline": None,
            "delta_iou": None,
            "marker": TimelineMarker.NEUTRAL,
        }

        if not self.__dict__.get("gt_compare_enabled", True):
            return snapshot

        ground_truth_boxes = getattr(self.sequence, "ground_truth_boxes", None)
        if not ground_truth_boxes or not 0 <= self.frame_idx < len(ground_truth_boxes):
            return snapshot

        gt_bbox = ground_truth_boxes[self.frame_idx]
        iou_full = compute_iou_xywh(full_output.get("bbox"), gt_bbox)
        iou_baseline = None
        delta_iou = None
        marker = TimelineMarker.NEUTRAL

        if baseline_output is not None:
            iou_baseline = compute_iou_xywh(baseline_output.get("bbox"), gt_bbox)
            delta_iou = iou_full - iou_baseline
            marker = classify_difference_marker(delta_iou, self.difference_iou_threshold)

        snapshot.update(
            {
                "gt_bbox": gt_bbox,
                "iou_full": iou_full,
                "iou_baseline": iou_baseline,
                "delta_iou": delta_iou,
                "marker": marker,
            }
        )
        return snapshot

    def _cache_rendered_frame(
        self,
        full_frame,
        baseline_frame,
        full_output: dict,
        baseline_output: dict | None,
        full_status: str,
        baseline_status: str,
        compare_snapshot: dict | None = None,
    ) -> None:
        if compare_snapshot is None:
            compare_snapshot = self._build_gt_compare_snapshot(full_output, baseline_output)

        full_bbox = full_output.get("bbox")
        baseline_bbox = baseline_output.get("bbox") if baseline_output is not None else None
        iou_full = compare_snapshot["iou_full"]
        iou_baseline = compare_snapshot["iou_baseline"]
        delta_iou = compare_snapshot["delta_iou"]
        marker = compare_snapshot["marker"]

        frame_text = f"{self.frame_idx}/{self.sequence.frame_count - 1}"
        full_info = {
            "sequence_name": self.sequence.seq_name,
            "frame_text": frame_text,
            "score": full_output.get("best_score"),
            "status": full_status,
            "gate_weights": full_output.get("gate_weights"),
            "gate_enabled": self.gate_checkbox.isChecked(),
            "bbox": full_bbox,
            "iou": iou_full,
        }
        baseline_info = None
        if baseline_frame is not None:
            baseline_info = {
                "sequence_name": self.sequence.seq_name,
                "frame_text": frame_text,
                "score": baseline_output.get("best_score") if baseline_output is not None else None,
                "status": baseline_status,
                "gate_weights": baseline_output.get("gate_weights") if baseline_output is not None else None,
                "gate_enabled": False,
                "bbox": baseline_bbox,
                "iou": iou_baseline,
            }

        self.playback_cache.store_frame(
            self.frame_idx,
            full_frame,
            baseline_frame,
            full_info,
            baseline_info,
            marker,
            iou_full,
            iou_baseline,
            delta_iou,
        )

        cached_range = self.playback_cache.cached_range()
        if cached_range is not None:
            self.timeline.set_cached_range(*cached_range)
            self.timeline.setValue(self.frame_idx)
        marker_map = self.playback_cache.marker_map() if self.__dict__.get("gt_compare_enabled", True) else {}
        self.timeline.set_marker_map(marker_map)

    def _show_cached_frame(self, frame_idx: int):
        if not self._has_cached_frame(frame_idx):
            return
        entry = self.playback_cache.get_entry(frame_idx)
        full_frame = self.playback_cache.get_frame_image(frame_idx, "full_gafm")
        baseline_frame = self.playback_cache.get_frame_image(frame_idx, "baseline")
        self.frame_idx = frame_idx
        if full_frame is not None:
            self.full_panel.set_frame(full_frame)
        full_info = entry.full_info or {}
        self.full_info.update_info(
            full_info.get("sequence_name", "-"),
            full_info.get("frame_text", "-"),
            full_info.get("score"),
            full_info.get("status", "-"),
            full_info.get("gate_weights"),
            bool(full_info.get("gate_enabled", False)),
            full_info.get("iou"),
        )

        if self.compare_requested and not self.baseline_failed and entry.baseline_info is not None:
            if baseline_frame is not None:
                self.base_panel.set_frame(baseline_frame)
            baseline_info = entry.baseline_info or {}
            self.base_info.update_info(
                baseline_info.get("sequence_name", "-"),
                baseline_info.get("frame_text", "-"),
                baseline_info.get("score"),
                baseline_info.get("status", "-"),
                baseline_info.get("gate_weights"),
                bool(baseline_info.get("gate_enabled", False)),
                baseline_info.get("iou"),
            )

        sequence_status = self.__dict__.get("sequence_status")
        if sequence_status is not None:
            sequence_status.setText(f"序列：{full_info.get('sequence_name', '-')}")
        frame_status = self.__dict__.get("frame_status")
        if frame_status is not None:
            frame_status.setText(f"帧号：{full_info.get('frame_text', '-')}")
        mode_status = self.__dict__.get("mode_status")
        if mode_status is not None:
            compare_state = build_compare_runtime_state(self.compare_requested, self.baseline_failed)
            mode_status.setText(f"模式：{compare_state['mode_label']}")
        self.timeline.setValue(frame_idx)

        if self.score_checkbox.isChecked():
            self.score_trend.set_compare_mode(
                self.compare_requested and not self.baseline_failed
            )
            full_info = entry.full_info or {}
            base_info_data = entry.baseline_info or {}
            self.score_trend.push(
                frame_idx,
                full_info.get("score"),
                full_info.get("iou"),
                base_info_data.get("score") if base_info_data else None,
                base_info_data.get("iou") if base_info_data else None,
                entry.delta_iou,
            )

    def render_current_frame(self):
        if self.sequence is None:
            return
        visible = read_rgb(self.sequence.visible_frames[self.frame_idx])
        infrared = read_rgb(self.sequence.infrared_frames[self.frame_idx])
        base_frame = concat_modalities(visible, infrared)

        initial_state = build_initial_render_state(self.current_bbox, self.compare_requested, self.baseline_failed)
        full_output = self.latest_outputs.get("full_gafm", {"bbox": initial_state["full_bbox"]})
        baseline_output = self.latest_outputs.get("baseline")
        compare_snapshot = self._build_gt_compare_snapshot(full_output, baseline_output)

        full_overlays = []
        if compare_snapshot["gt_bbox"] is not None:
            full_overlays.append({"bbox": compare_snapshot["gt_bbox"], "color": GT_COLOR, "label": "GT"})
        full_overlays.append(
            {"bbox": full_output.get("bbox", initial_state["full_bbox"]), "color": MODEL_COLORS["full_gafm"], "label": "Full"}
        )
        frame_full = draw_bbox_overlays(base_frame, full_overlays)
        self.full_panel.set_frame(frame_full)
        full_status = build_startup_status_text("refill") if not self.buffer_ready else "Running"
        self.full_info.update_info(
            self.sequence.seq_name,
            f"{self.frame_idx}/{self.sequence.frame_count - 1}",
            full_output.get("best_score"),
            full_status,
            full_output.get("gate_weights"),
            self.gate_checkbox.isChecked(),
            compare_snapshot["iou_full"],
        )

        self.curve_widget.set_enabled_state(self.curve_checkbox.isChecked())
        if self.curve_checkbox.isChecked() and full_output.get("gate_weights") is not None:
            self.curve_widget.push(full_output.get("gate_weights"))

        if self.score_checkbox.isChecked():
            self.score_trend.set_compare_mode(
                self.compare_requested and not self.baseline_failed
            )
            baseline_out = self.latest_outputs.get("baseline")
            self.score_trend.push(
                self.frame_idx,
                full_output.get("best_score"),
                compare_snapshot.get("iou_full"),
                baseline_out.get("best_score") if baseline_out else None,
                compare_snapshot.get("iou_baseline"),
                compare_snapshot.get("delta_iou"),
            )

        compare_state = build_compare_runtime_state(self.compare_requested, self.baseline_failed)
        frame_base = None
        baseline_status = compare_state["baseline_status"]
        if compare_state["show_baseline_panel"]:
            base_output = baseline_output or {"bbox": initial_state["baseline_bbox"]}
            baseline_overlays = []
            if compare_snapshot["gt_bbox"] is not None:
                baseline_overlays.append({"bbox": compare_snapshot["gt_bbox"], "color": GT_COLOR, "label": "GT"})
            baseline_overlays.append(
                {"bbox": base_output.get("bbox", initial_state["baseline_bbox"]), "color": MODEL_COLORS["baseline"], "label": "Base"}
            )
            frame_base = draw_bbox_overlays(base_frame, baseline_overlays)
            if self.base_panel.isVisible():
                self.base_panel.set_frame(frame_base)
            self.base_info.update_info(
                self.sequence.seq_name,
                f"{self.frame_idx}/{self.sequence.frame_count - 1}",
                base_output.get("best_score"),
                baseline_status,
                None,
                False,
                compare_snapshot["iou_baseline"],
            )

        self._cache_rendered_frame(
            frame_full,
            frame_base,
            full_output,
            baseline_output,
            full_status,
            baseline_status,
            compare_snapshot,
        )

        self.sequence_status.setText(f"序列：{self.sequence.seq_name}")
        self.frame_status.setText(f"帧号：{self.frame_idx}/{self.sequence.frame_count - 1}")
        self.mode_status.setText(f"模式：{compare_state['mode_label']}")
        self.server_status.setText(f"Server: {'Connected' if self.server_connected else 'Disconnected'}")

    def _sync_compare_visibility(self, enabled: bool):
        self.base_panel.setVisible(enabled)
        self.base_info.setVisible(enabled)
        if hasattr(self, "content_layout"):
            if enabled:
                self.content_layout.setColumnStretch(0, 1)
                self.content_layout.setColumnStretch(1, 1)
            else:
                self.content_layout.setColumnStretch(0, 1)
                self.content_layout.setColumnStretch(1, 0)

    def _sync_curve_visibility(self, enabled: bool):
        self.curve_widget.setVisible(enabled)

    def _sync_score_trend_visibility(self, enabled: bool):
        self.score_trend.setVisible(enabled)

    # ------------------------------------------------------------------
    # local cache mode
    # ------------------------------------------------------------------
    _cache_base_url = "http://127.0.0.1:8011"
    _remote_base_url = "http://127.0.0.1:8010"

    def _toggle_cache_mode(self, enabled: bool):
        if enabled:
            self.remote.api_base_url = self._cache_base_url
            self.server_status.setText("Server: Local Cache (precomputed)")
            self.hint_label.setText("Local cache mode — no GPU needed")
        else:
            self.remote.api_base_url = self._remote_base_url
            self.server_status.setText(UI_TEXT["server_status_unknown"])
            self.hint_label.setText(UI_TEXT["hint_connect_ssh"])

    def _sync_cache_checkbox(self):
        if self._selected_init_mode() == INIT_MODE_MANUAL:
            self.cache_checkbox.setChecked(False)
            self.cache_checkbox.setEnabled(False)
        else:
            self.cache_checkbox.setEnabled(True)

    def _set_start_controls_enabled(self, enabled: bool):
        self.start_button.setEnabled(enabled)
        self.sequence_combo.setEnabled(enabled)
        self.init_mode_combo.setEnabled(enabled)
        self.compare_checkbox.setEnabled(enabled)
        self.score_checkbox.setEnabled(enabled)
        self.connect_button.setEnabled(enabled)
        self.retry_button.setEnabled(enabled)

    def closeEvent(self, event) -> None:
        self.health_timer.stop()
        self.timer.stop()
        if self.startup_worker is not None:
            self.startup_worker.quit()
            self.startup_worker.wait()
        for worker in self.fetch_workers.values():
            worker.quit()
            worker.wait()
        for session_id in list(self.sessions.values()):
            try:
                self.remote.close(session_id)
            except Exception:
                pass
        self.sessions.clear()
        if hasattr(self, "launcher") and self.launcher is not None:
            try:
                self.launcher.stop()
            except Exception:
                pass
        event.accept()

    # ------------------------------------------------------------------
    # one-click server management
    # ------------------------------------------------------------------
    def _toggle_connection(self):
        if self.server_connected:
            self.launcher.stop()
            self.server_connected = False
            self.connect_button.setText("连接服务器")
            self.server_status.setText(UI_TEXT["server_status_disconnected"])
            self.hint_label.setText(UI_TEXT["hint_connect_ssh"])
            self.status.showMessage("服务器已断开")
        else:
            self.connect_button.setEnabled(False)
            self.connect_button.setText("Connecting...")
            self.status.showMessage(f"Connecting to {self.launcher.target_display()} ...")
            QApplication.processEvents()
            try:
                ok = self.launcher.start()
            except Exception as exc:
                ok = False
                self.logger.log("launcher_start_failed", error=str(exc))
            if ok:
                self.server_connected = True
                self.connect_button.setText("Disconnect")
                self._update_health_display()
                self.status.showMessage("Server connected")
            else:
                self.server_connected = False
                self.connect_button.setText("Retry")
                self.status.showMessage("Connection failed — check that the server is reachable")
            self.connect_button.setEnabled(True)

    def _update_health_display(self):
        try:
            info = self.remote.health()
            pool = info.get("pool", {})
            if pool:
                parts = []
                for model, p in pool.items():
                    name = model.split("_")[0].capitalize()
                    parts.append(f"{name}: {p['ready']} ready + {p['loading']} loading")
                pool_text = " | ".join(parts)
                self.server_status.setText(f"Server: Connected  [{pool_text}]")
            else:
                self.server_status.setText(UI_TEXT["server_status_connected"])
            self.hint_label.setText(UI_TEXT["hint_connected"])
        except Exception:
            self.server_status.setText(UI_TEXT["server_status_connected"])
            self.hint_label.setText(UI_TEXT["hint_connected"])

    def _update_header_status(self, status_text: str):
        self.status.showMessage(status_text)

    def check_server_health(self, show_popup: bool = True):
        try:
            info = self.remote.health()
            self.server_connected = True
            pool = info.get("pool", {})
            if pool:
                parts = []
                for model, p in pool.items():
                    name = model.split("_")[0].capitalize()
                    parts.append(f"{name}: {p['ready']} ready + {p['loading']} loading")
                pool_text = " | ".join(parts)
                self.server_status.setText(f"Server: Connected  [{pool_text}]")
            else:
                self.server_status.setText(UI_TEXT["server_status_connected"])
            self.hint_label.setText(UI_TEXT["hint_connected"])
            if show_popup:
                self.status.showMessage(UI_TEXT["server_connected_message"])
        except Exception as exc:
            self.server_connected = False
            self.logger.log("health_check_failed", error=str(exc))
            self.server_status.setText(UI_TEXT["server_status_disconnected"])
            self.hint_label.setText(UI_TEXT["hint_connect_ssh"])
            if show_popup:
                QMessageBox.warning(
                    self,
                    UI_TEXT["server_warning_title"],
                    f"{exc}\n\n请先在另一个终端建立 SSH 隧道：\n{self.remote.tunnel_command}",
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=UI_TEXT["argparse_description"])
    parser.add_argument("--config", type=str, default=None, help="Client config file path")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    config = load_client_config(args.config)
    window = DemoWindow(config)
    window.resize(1600, 1080)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
