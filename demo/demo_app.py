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

from demo.config_loader import load_client_config
from demo.playback_cache import PlaybackCache
from demo.remote_client import RemoteClient
from demo.roi_selector import RoiSelectorDialog
from demo.runtime_log import DemoRuntimeLogger
from demo.sequence_loader import SequenceResolver
from demo.widgets import (
    GateCurveWidget,
    InfoPanel,
    PlaybackTimeline,
    VideoPanel,
    concat_modalities,
    draw_bbox,
    read_rgb,
    to_qpixmap,
)
from demo.workers import BatchFetchWorker, StartupWorker


MODEL_COLORS = {
    "full_gafm": (0, 255, 0),
    "baseline": (255, 120, 0),
}


def build_startup_status_text(stage: str) -> str:
    labels = {
        "idle": "绌洪棽",
        "health": "Connecting to server",
        "full_init": "Initializing full model",
        "baseline_init": "Initializing baseline model",
        "ready": "Running",
        "error": "閿欒",
        "buffering": "Buffering",
        "refill": "Refilling buffer",
    }
    return labels.get(stage, "Processing")


def build_compare_runtime_state(compare_requested: bool, baseline_failed: bool) -> dict:
    if compare_requested:
        return {
            "show_baseline_panel": True,
            "mode_label": "Compare mode",
            "baseline_status": "Init failed" if baseline_failed else "Running",
        }
    return {
        "show_baseline_panel": False,
        "mode_label": "Single model",
        "baseline_status": "Disabled",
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
        self.setWindowTitle("GAFTrack 璺熻釜婕旂ず绯荤粺")
        self.remote = RemoteClient(self.client_cfg["api_base_url"])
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
        self.connect_button = QPushButton("Connect Server")
        self.retry_button = QPushButton("Retry Health Check")
        self.start_button = QPushButton("Start")
        self.pause_button = QPushButton("鏆傚仠")
        self.reset_button = QPushButton("閲嶇疆")
        self.compare_checkbox = QCheckBox("瀵规瘮妯″紡")
        self.compare_checkbox.setChecked(bool(self.client_cfg["compare_mode"]))
        self.gate_checkbox = QCheckBox("鏄剧ず闂ㄦ帶")
        self.gate_checkbox.setChecked(bool(self.client_cfg["show_gate_weights"]))
        self.curve_checkbox = QCheckBox("鏄剧ず鏇茬嚎")
        self.curve_checkbox.setChecked(bool(self.client_cfg["show_gate_curve"]))
        for widget in [
            QLabel("搴忓垪"), self.sequence_combo,
            self.connect_button, self.retry_button,
            self.start_button, self.pause_button, self.reset_button,
            self.compare_checkbox, self.gate_checkbox, self.curve_checkbox,
        ]:
            controls.addWidget(widget)
        controls.addStretch(1)
        main_layout.addLayout(controls)

        status_row = QHBoxLayout()
        self.sequence_status = QLabel("搴忓垪锛?")
        self.frame_status = QLabel("甯у彿锛?")
        self.mode_status = QLabel("Mode: Compare")
        self.server_status = QLabel("鏈嶅姟鍣細鏈煡")
        self.hint_label = QLabel("濡傛湭杩炴帴锛岃鍏堝缓绔?SSH 闅ч亾")
        for label in [self.sequence_status, self.frame_status, self.mode_status, self.server_status, self.hint_label]:
            label.setStyleSheet("font-weight: 600; padding: 4px 12px;")
            status_row.addWidget(label)
        status_row.addStretch(1)
        main_layout.addLayout(status_row)

        content_layout = QGridLayout()
        self.full_panel = VideoPanel("瀹屾暣 GAFM")
        self.base_panel = VideoPanel("鍩虹嚎妯″瀷")
        self.full_info = InfoPanel("瀹屾暣 GAFM 淇℃伅")
        self.base_info = InfoPanel("鍩虹嚎妯″瀷淇℃伅")
        self.curve_widget = GateCurveWidget()
        self.timeline = PlaybackTimeline()

        content_layout.addWidget(self.full_panel, 0, 0)
        content_layout.addWidget(self.base_panel, 0, 1)
        content_layout.addWidget(self.full_info, 1, 0)
        content_layout.addWidget(self.base_info, 1, 1)
        content_layout.addWidget(self.curve_widget, 2, 0, 1, 2)
        main_layout.addLayout(content_layout)
        main_layout.addWidget(self.timeline)

        self.status = QStatusBar()
        self.setStatusBar(self.status)

        self.connect_button.clicked.connect(self.check_server_health)
        self.retry_button.clicked.connect(self.check_server_health)
        self.start_button.clicked.connect(self.start_demo)
        self.pause_button.clicked.connect(self.pause_demo)
        self.reset_button.clicked.connect(self.reset_demo)
        self.compare_checkbox.toggled.connect(self._sync_compare_visibility)
        self.curve_checkbox.toggled.connect(self._sync_curve_visibility)
        self.timeline.scrub_started.connect(self._handle_timeline_scrub_started)
        self.timeline.preview_requested.connect(self._handle_timeline_preview)
        self.timeline.seek_committed.connect(self._handle_timeline_seek)

        self._sync_compare_visibility(self.compare_checkbox.isChecked())
        self._sync_curve_visibility(self.curve_checkbox.isChecked())
        self.status.showMessage(f"Loaded {len(sequence_names)} valid sequences")
        self._update_header_status("绌洪棽")
        self.check_server_health(show_popup=False)
        self.health_timer.start(int(self.client_cfg.get("health_check_interval_ms", 3000)))

    def start_demo(self):
        try:
            seq_name = self.sequence_combo.currentText()
            if not seq_name:
                raise RuntimeError("鏈€夋嫨搴忓垪")
            self.sequence = self.resolver.resolve(seq_name)
            visible = read_rgb(self.sequence.visible_frames[0])
            infrared = read_rgb(self.sequence.infrared_frames[0])
            first_frame = concat_modalities(visible, infrared)
            selector = RoiSelectorDialog(to_qpixmap(first_frame))
            if selector.exec_() != selector.Accepted:
                return
            bbox = selector.get_bbox()
            if bbox is None:
                raise RuntimeError("No target selected")
            self.reset_demo(keep_status=True)
            self.sequence = self.resolver.resolve(seq_name)
            self.current_bbox = bbox
            self.compare_requested = self.compare_checkbox.isChecked()
            self.baseline_failed = False
            self.baseline_error = ""
            self.health_timer.stop()
            self._set_start_controls_enabled(False)
            self.logger.log("start_clicked", seq_name=seq_name, compare_requested=self.compare_requested)
            self._start_startup_worker(seq_name, bbox)
        except Exception as exc:
            self.server_connected = False
            self.logger.log("start_failed_before_worker", error=str(exc))
            QMessageBox.critical(self, "婕旂ず閿欒", str(exc))
            self._update_header_status("閿欒")

    def pause_demo(self):
        if self.timer.isActive():
            self.timer.stop()
            self.playback_state = "live_paused"
            self._update_header_status("Paused")
        elif self.sequence is not None and self.buffer_ready:
            interval_ms = build_timer_interval_ms(self.display_fps)
            if self.replay_cursor is not None and self._has_cached_frame(self.replay_cursor):
                self.playback_state = "cached_playing"
            else:
                self.playback_state = "live_playing"
            self.timer.start(interval_ms)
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
        self.timeline.clear()
        self.full_panel.image_label.setText("鏆傛棤鐢婚潰")
        self.base_panel.image_label.setText("鏆傛棤鐢婚潰")
        self.full_info.update_info("-", "-", None, "绌洪棽", None, self.gate_checkbox.isChecked())
        self.base_info.update_info("-", "-", None, "绌洪棽", None, False)
        self._set_start_controls_enabled(True)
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
            self._update_header_status("鎾斁缁撴潫")
            return
        if next_frame not in self.result_buffer_full:
            self.playback_state = "live_buffering"
            self._update_header_status(build_startup_status_text("refill"))
            self.logger.log("buffer_underrun", frame_idx=next_frame)
            self._maybe_request_more_batches()
            return
        self.frame_idx = next_frame
        self.latest_outputs = {"full_gafm": self.result_buffer_full.pop(next_frame)}
        if self.compare_requested and not self.baseline_failed and next_frame in self.result_buffer_baseline:
            self.latest_outputs["baseline"] = self.result_buffer_baseline.pop(next_frame)
        self.next_display_frame += 1
        self.render_current_frame()
        self.playback_state = "live_playing"
        self._update_header_status("Running")
        self._maybe_request_more_batches()

    def _start_startup_worker(self, seq_name: str, bbox):
        self.startup_worker = StartupWorker(
            self.client_cfg["api_base_url"],
            seq_name,
            bbox,
            self.compare_requested,
            self.log_path,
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
            self.client_cfg["api_base_url"],
            session_id,
            start_frame,
            self.batch_size,
            model_key,
            self.log_path,
            self.sequence.seq_name if self.sequence is not None else "",
        )
        worker.batch_ready.connect(self._handle_batch_ready)
        worker.error_raised.connect(self._handle_batch_error)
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
        self._update_header_status(build_startup_status_text("buffering"))
        self.render_current_frame()
        if self.baseline_failed:
            self.status.showMessage(f"鍩虹嚎妯″瀷鍒濆鍖栧け璐ワ細{self.baseline_error}")
        self._prime_initial_batches()

    def _prime_initial_batches(self):
        self._start_batch_fetch_worker("full_gafm", self.sessions["full_gafm"], self.next_fetch_frame_full)
        if self.compare_requested and not self.baseline_failed and "baseline" in self.sessions:
            self._start_batch_fetch_worker("baseline", self.sessions["baseline"], self.next_fetch_frame_baseline)

    def _handle_startup_failed(self, message: str):
        self.server_connected = False
        self._set_start_controls_enabled(True)
        self._update_header_status(build_startup_status_text("error"))
        QMessageBox.critical(self, "婕旂ず閿欒", message)

    def _clear_startup_worker(self):
        self.startup_worker = None

    def _handle_batch_ready(self, model_key: str, start_frame: int, results: list):
        target_buffer = self.result_buffer_full if model_key == "full_gafm" else self.result_buffer_baseline
        for item in results:
            target_buffer[item["frame_idx"]] = item
        if results:
            next_frame = max(item["frame_idx"] for item in results) + 1
            if model_key == "full_gafm":
                self.next_fetch_frame_full = max(self.next_fetch_frame_full, next_frame)
            else:
                self.next_fetch_frame_baseline = max(self.next_fetch_frame_baseline, next_frame)
        self._maybe_start_playback()
        self._maybe_request_more_batches()

    def _handle_batch_error(self, message: str):
        self.timer.stop()
        self.logger.log("ui_batch_error", frame_idx=self.frame_idx, error=message, sessions=self.sessions)
        self._update_header_status("閿欒")
        QMessageBox.critical(self, "璺熻釜閿欒", message)

    def _clear_batch_worker(self, model_key: str):
        self.fetch_workers.pop(model_key, None)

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
            self._update_header_status("Running")

    def _maybe_request_more_batches(self):
        if self.playback_state == "timeline_preview":
            return
        full_available = len([idx for idx in self.result_buffer_full if idx >= self.next_display_frame])
        if full_available < self.buffer_low_watermark and "full_gafm" in self.sessions and "full_gafm" not in self.fetch_workers:
            self.logger.log("buffer_refill_needed", model_key="full_gafm", available_frames=full_available)
            self._start_batch_fetch_worker("full_gafm", self.sessions["full_gafm"], self.next_fetch_frame_full)
        if self.compare_requested and not self.baseline_failed and "baseline" in self.sessions:
            base_available = len([idx for idx in self.result_buffer_baseline if idx >= self.next_display_frame])
            if base_available < self.buffer_low_watermark and "baseline" not in self.fetch_workers:
                self.logger.log("buffer_refill_needed", model_key="baseline", available_frames=base_available)
                self._start_batch_fetch_worker("baseline", self.sessions["baseline"], self.next_fetch_frame_baseline)

    def _handle_timeline_scrub_started(self, frame_idx: int):
        if self.timer.isActive():
            self.timer.stop()
        self.playback_state = "timeline_preview"
        self._show_cached_frame(frame_idx)
        self._update_header_status("Timeline Preview")

    def _handle_timeline_preview(self, frame_idx: int):
        if self.timer.isActive():
            self.timer.stop()
        self.playback_state = "timeline_preview"
        self._show_cached_frame(frame_idx)

    def _handle_timeline_seek(self, frame_idx: int):
        if self.timer.isActive():
            self.timer.stop()
        self.frame_idx = frame_idx
        self.replay_cursor = frame_idx + 1
        self.playback_state = "live_paused"
        self._show_cached_frame(frame_idx)
        self._update_header_status("Paused")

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

    def _show_cached_frame(self, frame_idx: int):
        if not self._has_cached_frame(frame_idx):
            return
        entry = self.playback_cache.get_entry(frame_idx)
        self.frame_idx = frame_idx
        self.latest_outputs = {"full_gafm": entry.full_info}
        if entry.baseline_info is not None:
            self.latest_outputs["baseline"] = entry.baseline_info
        if self.sequence is not None:
            self.render_current_frame()

    def render_current_frame(self):
        if self.sequence is None:
            return
        visible = read_rgb(self.sequence.visible_frames[self.frame_idx])
        infrared = read_rgb(self.sequence.infrared_frames[self.frame_idx])
        base_frame = concat_modalities(visible, infrared)

        initial_state = build_initial_render_state(self.current_bbox, self.compare_requested, self.baseline_failed)
        full_output = self.latest_outputs.get("full_gafm", {"bbox": initial_state["full_bbox"]})
        frame_full = draw_bbox(base_frame, full_output.get("bbox", initial_state["full_bbox"]), MODEL_COLORS["full_gafm"], "瀹屾暣 GAFM")
        self.full_panel.set_frame(frame_full)
        self.full_info.update_info(
            self.sequence.seq_name,
            f"{self.frame_idx}/{self.sequence.frame_count - 1}",
            full_output.get("best_score"),
            build_startup_status_text("refill") if not self.buffer_ready else "Running",
            full_output.get("gate_weights"),
            self.gate_checkbox.isChecked(),
        )

        self.curve_widget.set_enabled_state(self.curve_checkbox.isChecked())
        if self.curve_checkbox.isChecked() and full_output.get("gate_weights") is not None:
            self.curve_widget.push(full_output.get("gate_weights"))

        compare_state = build_compare_runtime_state(self.compare_requested, self.baseline_failed)
        if compare_state["show_baseline_panel"] and self.base_panel.isVisible():
            base_output = self.latest_outputs.get("baseline", {"bbox": initial_state["baseline_bbox"]})
            frame_base = draw_bbox(base_frame, base_output.get("bbox", initial_state["baseline_bbox"]), MODEL_COLORS["baseline"], "鍩虹嚎妯″瀷")
            self.base_panel.set_frame(frame_base)
            self.base_info.update_info(
                self.sequence.seq_name,
                f"{self.frame_idx}/{self.sequence.frame_count - 1}",
                base_output.get("best_score"),
                compare_state["baseline_status"],
                None,
                False,
            )

        self.sequence_status.setText(f"Sequence: {self.sequence.seq_name}")
        self.frame_status.setText(f"Frame: {self.frame_idx}/{self.sequence.frame_count - 1}")
        self.mode_status.setText(f"Mode: {compare_state['mode_label']}")
        self.server_status.setText(f"Server: {'Connected' if self.server_connected else 'Disconnected'}")

    def _sync_compare_visibility(self, enabled: bool):
        self.base_panel.setVisible(enabled)
        self.base_info.setVisible(enabled)

    def _sync_curve_visibility(self, enabled: bool):
        self.curve_widget.setVisible(enabled)

    def _set_start_controls_enabled(self, enabled: bool):
        self.start_button.setEnabled(enabled)
        self.sequence_combo.setEnabled(enabled)
        self.compare_checkbox.setEnabled(enabled)
        self.connect_button.setEnabled(enabled)
        self.retry_button.setEnabled(enabled)

    def _update_header_status(self, status_text: str):
        self.status.showMessage(status_text)

    def check_server_health(self, show_popup: bool = True):
        try:
            self.remote.health()
            self.server_connected = True
            self.server_status.setText("Server: Connected")
            self.hint_label.setText("Connection healthy; you can start the demo directly")
            if show_popup:
                self.status.showMessage("Server connection successful")
        except Exception as exc:
            self.server_connected = False
            self.logger.log("health_check_failed", error=str(exc))
            self.server_status.setText("Server: Disconnected")
            self.hint_label.setText("濡傛湭杩炴帴锛岃鍏堝缓绔?SSH 闅ч亾")
            if show_popup:
                QMessageBox.warning(
                    self,
                    "鏈嶅姟鍣ㄦ湭杩炴帴",
                    f"{exc}\n\n璇峰厛鍦ㄥ彟涓€涓粓绔缓绔?SSH 闅ч亾锛歕nssh -N -L 8010:127.0.0.1:8010 -p 32505 root@connect.westc.seetacloud.com",
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="鍚姩鏈湴 PyQt5 婕旂ず绋嬪簭")
    parser.add_argument("--config", type=str, default=None, help="Client config file path")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    config = load_client_config(args.config)
    window = DemoWindow(config)
    window.resize(1560, 1020)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
