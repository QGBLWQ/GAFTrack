from __future__ import annotations

from collections import deque
from typing import List, Optional, Sequence

import cv2
import numpy as np
from PyQt5.QtCore import QRect, Qt, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QFrame, QLabel, QSlider, QSizePolicy, QStyle, QStyleOptionSlider, QVBoxLayout, QWidget

from demo.playback_cache import TimelineMarker


def read_rgb(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def concat_modalities(visible: np.ndarray, infrared: np.ndarray) -> np.ndarray:
    divider = np.full((visible.shape[0], 6, 3), 225, dtype=np.uint8)
    return np.concatenate([visible, divider, infrared], axis=1)


def draw_bbox_overlays(frame: np.ndarray, overlays) -> np.ndarray:
    canvas = frame.copy()
    offset = frame.shape[1] // 2 + 3

    for overlay_idx, overlay in enumerate(overlays):
        bbox = overlay.get("bbox")
        if bbox is None:
            continue
        color = overlay["color"]
        label = overlay.get("label")
        x, y, w, h = [int(v) for v in bbox]
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3)
        cv2.rectangle(canvas, (x + offset, y), (x + w + offset, y + h), color, 3)
        if label:
            cv2.putText(canvas, label, (12, 28 + overlay_idx * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return canvas



def to_qpixmap(frame: np.ndarray) -> QPixmap:
    h, w, ch = frame.shape
    image = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
    return QPixmap.fromImage(image.copy())


class VideoPanel(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet("QFrame { background: #161616; border: 1px solid #404040; border-radius: 6px; }")
        self._source_pixmap: Optional[QPixmap] = None
        self.title = QLabel(title)
        title_font = QFont()
        title_font.setPointSize(13)
        title_font.setBold(True)
        self.title.setFont(title_font)
        self.title.setAlignment(Qt.AlignCenter)
        self.title.setStyleSheet("color: white; padding: 6px;")
        self.image_label = QLabel("No frame")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(1, 1)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setStyleSheet("color: #cfcfcf; background: #222;")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout = QVBoxLayout(self)
        layout.addWidget(self.title)
        layout.addWidget(self.image_label)

    def set_frame(self, frame: np.ndarray) -> None:
        self._source_pixmap = to_qpixmap(frame)
        self._refresh_scaled_pixmap()

    def clear_frame(self, text: str = "No frame") -> None:
        self._source_pixmap = None
        self.image_label.clear()
        self.image_label.setText(text)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_scaled_pixmap()

    def _refresh_scaled_pixmap(self) -> None:
        if self._source_pixmap is None:
            return
        scaled = self._source_pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled)


class PlaybackTimeline(QSlider):
    scrub_started = pyqtSignal(int)
    preview_requested = pyqtSignal(int)
    seek_committed = pyqtSignal(int)

    def __init__(self):
        super().__init__(Qt.Horizontal)
        self._cached_start: int | None = None
        self._cached_end: int | None = None
        self._marker_map: dict[int, TimelineMarker] = {}
        self.setTracking(True)
        self.sliderPressed.connect(self._handle_slider_pressed)
        self.sliderMoved.connect(self._handle_slider_moved)
        self.sliderReleased.connect(self._handle_slider_released)
        self.clear()

    def clear(self) -> None:
        self._cached_start = None
        self._cached_end = None
        self._marker_map = {}
        self.setRange(0, 0)
        self.setValue(0)
        self.setEnabled(False)
        self.update()

    def set_cached_range(self, start_frame, end_frame) -> None:
        if start_frame is None or end_frame is None:
            self.clear()
            return
        self._cached_start = int(start_frame)
        self._cached_end = int(end_frame)
        self.setRange(self._cached_start, self._cached_end)
        self.setValue(self.clamp_to_cached_frame(self.value()))
        self.setEnabled(True)
        self.update()

    def set_marker_map(self, marker_map) -> None:
        self._marker_map = dict(marker_map)
        self.update()

    def clamp_to_cached_frame(self, frame_idx):
        if self._cached_start is None or self._cached_end is None:
            return int(frame_idx)
        return max(self._cached_start, min(self._cached_end, int(frame_idx)))

    def _handle_slider_pressed(self) -> None:
        if self._cached_start is None or self._cached_end is None:
            return
        self.scrub_started.emit(self.clamp_to_cached_frame(self.value()))

    def _handle_slider_moved(self, value) -> None:
        if self._cached_start is None or self._cached_end is None:
            return
        clamped = self.clamp_to_cached_frame(value)
        if clamped != int(value):
            self.setSliderPosition(clamped)
        self.preview_requested.emit(clamped)

    def _handle_slider_released(self) -> None:
        if self._cached_start is None or self._cached_end is None:
            return
        clamped = self.clamp_to_cached_frame(self.value())
        if clamped != self.value():
            self.setValue(clamped)
        self.seek_committed.emit(clamped)

    def keyPressEvent(self, event) -> None:
        previous_value = self.value()
        super().keyPressEvent(event)
        self._emit_non_drag_seek_if_value_changed(previous_value)

    def mousePressEvent(self, event) -> None:
        previous_value = self.value()
        super().mousePressEvent(event)
        if not self.isSliderDown():
            self._emit_non_drag_seek_if_value_changed(previous_value)

    def _emit_non_drag_seek_if_value_changed(self, previous_value: int) -> None:
        if self._cached_start is None or self._cached_end is None:
            return
        current_value = self.clamp_to_cached_frame(self.value())
        if current_value == previous_value:
            return
        if current_value != self.value():
            self.setValue(current_value)
        self.preview_requested.emit(current_value)
        self.seek_committed.emit(current_value)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._marker_map or self._cached_start is None or self._cached_end is None:
            return

        option = QStyleOptionSlider()
        self.initStyleOption(option)
        groove = self.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderGroove, self)
        if groove.width() <= 0 or self._cached_end <= self._cached_start:
            return

        painter = QPainter(self)
        marker_y = groove.center().y() - 3
        marker_h = 6
        span = max(1, self._cached_end - self._cached_start)

        for frame_idx, marker in sorted(self._marker_map.items()):
            color = None
            if marker == TimelineMarker.FULL_ADVANTAGE:
                color = Qt.green
            elif marker == TimelineMarker.BASELINE_ADVANTAGE:
                color = Qt.red
            if color is None:
                continue

            rel_start = (self.clamp_to_cached_frame(frame_idx) - self._cached_start) / span
            rel_end = (self.clamp_to_cached_frame(frame_idx + 1) - self._cached_start) / span
            x1 = groove.left() + int(rel_start * groove.width())
            x2 = groove.left() + int(rel_end * groove.width())
            width = max(2, x2 - x1)
            painter.fillRect(QRect(x1, marker_y, width, marker_h), color)


class GateBarWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.rgb_value = None
        self.tir_value = None
        self.setMinimumHeight(44)

    def set_values(self, gate_weights: Optional[Sequence[float]]) -> None:
        if gate_weights is None:
            self.rgb_value = None
            self.tir_value = None
        else:
            self.rgb_value = float(gate_weights[0])
            self.tir_value = float(gate_weights[1])
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.white)
        painter.setPen(QPen(Qt.gray, 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if self.rgb_value is None or self.tir_value is None:
            painter.drawText(self.rect(), Qt.AlignCenter, "无门控数据")
            return
        margin = 10
        bar_y = self.height() // 2 - 7
        bar_h = 14
        total_w = max(1, self.width() - 2 * margin)
        rgb_w = int(total_w * self.rgb_value)
        tir_w = max(0, total_w - rgb_w)
        painter.fillRect(margin, bar_y, rgb_w, bar_h, Qt.red)
        painter.fillRect(margin + rgb_w, bar_y, tir_w, bar_h, Qt.blue)
        painter.drawText(10, 16, f"RGB {self.rgb_value:.2f}")
        painter.drawText(self.width() - 95, 16, f"TIR {self.tir_value:.2f}")


class InfoPanel(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet("QFrame { background: #f7f7f7; border: 1px solid #d0d0d0; border-radius: 6px; }")
        self.title = QLabel(title)
        font = QFont()
        font.setPointSize(11)
        font.setBold(True)
        self.title.setFont(font)
        self.sequence_label = QLabel("序列：-")
        self.frame_label = QLabel("帧号：-")
        self.score_label = QLabel("置信分数：-")
        self.status_label = QLabel("状态：空闲")
        self.iou_label = QLabel("IoU：-")
        self.gate_bar = GateBarWidget()
        layout = QVBoxLayout(self)
        layout.addWidget(self.title)
        layout.addWidget(self.sequence_label)
        layout.addWidget(self.frame_label)
        layout.addWidget(self.score_label)
        layout.addWidget(self.status_label)
        layout.addWidget(self.iou_label)
        layout.addWidget(self.gate_bar)

    def update_info(
        self,
        sequence_name: str,
        frame_text: str,
        score: Optional[float],
        status: str,
        gate_weights: Optional[Sequence[float]],
        gate_enabled: bool,
        iou: Optional[float] = None,
    ) -> None:
        self.sequence_label.setText(f"序列：{sequence_name or '-'}")
        self.frame_label.setText(f"帧号：{frame_text}")
        self.score_label.setText("置信分数：-" if score is None else f"置信分数：{score:.3f}")
        self.status_label.setText(f"状态：{status}")
        self.iou_label.setText("IoU：-" if iou is None else f"IoU：{iou:.3f}")
        self.gate_bar.setVisible(gate_enabled)
        self.gate_bar.set_values(gate_weights if gate_enabled else None)


class GateCurveWidget(QFrame):
    def __init__(self, max_points: int = 200):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumHeight(180)
        self.rgb_values = deque(maxlen=max_points)
        self.tir_values = deque(maxlen=max_points)
        self.enabled = True

    def push(self, gate_weights: Optional[Sequence[float]]) -> None:
        if gate_weights is None:
            return
        self.rgb_values.append(float(gate_weights[0]))
        self.tir_values.append(float(gate_weights[1]))
        self.update()

    def clear(self) -> None:
        self.rgb_values.clear()
        self.tir_values.clear()
        self.update()

    def set_enabled_state(self, enabled: bool) -> None:
        self.enabled = enabled
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.white)
        painter.setPen(QPen(Qt.gray, 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        painter.drawText(12, 18, "门控权重变化曲线")
        if not self.enabled:
            painter.drawText(self.rect(), Qt.AlignCenter, "曲线已隐藏")
            return
        if len(self.rgb_values) < 2:
            painter.drawText(self.rect(), Qt.AlignCenter, "等待门控数据...")
            return
        painter.setPen(QPen(Qt.red, 2))
        self._draw_series(painter, list(self.rgb_values), Qt.red)
        painter.setPen(QPen(Qt.blue, 2))
        self._draw_series(painter, list(self.tir_values), Qt.blue)
        painter.drawText(16, self.height() - 10, "RGB")
        painter.drawText(64, self.height() - 10, "TIR")

    def _draw_series(self, painter: QPainter, values: List[float], color):
        pen = QPen(color, 2)
        painter.setPen(pen)
        width = max(1, self.width() - 24)
        height = max(1, self.height() - 40)
        points = []
        for idx, value in enumerate(values):
            x = 12 + int(idx * width / max(1, len(values) - 1))
            y = 28 + int((1.0 - max(0.0, min(1.0, value))) * height)
            points.append((x, y))
        for i in range(len(points) - 1):
            painter.drawLine(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1])
