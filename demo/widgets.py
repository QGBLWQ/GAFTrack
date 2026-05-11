from __future__ import annotations

from collections import deque
from typing import List, Optional, Sequence

import cv2
import numpy as np
from PyQt5.QtCore import QRect, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QFrame, QLabel, QSlider, QSizePolicy, QStyle, QStyleOptionSlider, QVBoxLayout, QWidget

from demo.playback_cache import TimelineMarker

BBOX_THICKNESS = 5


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
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, BBOX_THICKNESS)
        cv2.rectangle(canvas, (x + offset, y), (x + w + offset, y + h), color, BBOX_THICKNESS)
        if label:
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 1.3, 2)
            label_x = 12
            label_y = 30 + overlay_idx * 38
            cv2.rectangle(canvas, (label_x - 4, label_y - th - 4),
                          (label_x + tw + 4, label_y + baseline), (0, 0, 0), -1)
            cv2.putText(canvas, label, (label_x, label_y),
                        cv2.FONT_HERSHEY_DUPLEX, 1.3, color, 2)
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
        title_font.setPointSize(16)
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
                color = QColor(0, 220, 100)
            elif marker == TimelineMarker.BASELINE_ADVANTAGE:
                color = QColor(255, 90, 90)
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
        self.setMinimumHeight(52)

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
        painter.fillRect(self.rect(), QColor("#2a2a2a"))
        painter.setPen(QPen(QColor("#505050"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if self.rgb_value is None or self.tir_value is None:
            painter.setPen(QColor("#888888"))
            painter.drawText(self.rect(), Qt.AlignCenter, "No gate data")
            return

        margin = 12
        bar_h = 18
        bar_y = (self.height() - bar_h) // 2
        total_w = max(1, self.width() - 2 * margin)
        rgb_w = int(total_w * self.rgb_value)
        tir_w = max(0, total_w - rgb_w)

        painter.fillRect(margin, bar_y, rgb_w, bar_h, QColor(0, 180, 255))
        painter.fillRect(margin + rgb_w, bar_y, tir_w, bar_h, QColor(255, 70, 70))

        pct_font = QFont()
        pct_font.setPointSize(12)
        pct_font.setBold(True)
        painter.setFont(pct_font)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(margin + 8, bar_y + bar_h - 5, f"RGB  {int(self.rgb_value * 100)}%")
        tir_label = f"TIR  {int(self.tir_value * 100)}%"
        tir_label_w = painter.fontMetrics().boundingRect(tir_label).width()
        painter.drawText(self.width() - margin - tir_label_w - 8, bar_y + bar_h - 5, tir_label)


class InfoPanel(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet("QFrame { background: #1e1e1e; border: 1px solid #404040; border-radius: 6px; }")
        self.title = QLabel(title)
        title_font = QFont()
        title_font.setPointSize(15)
        title_font.setBold(True)
        self.title.setFont(title_font)
        self.title.setStyleSheet("color: #ffffff; padding: 4px;")
        data_font = QFont()
        data_font.setPointSize(12)
        self.sequence_label = QLabel("Sequence: -")
        self.frame_label = QLabel("Frame: -")
        self.score_label = QLabel("Score: -")
        self.status_label = QLabel("Status: Idle")
        self.iou_label = QLabel("IoU: -")
        for lbl in [self.sequence_label, self.frame_label, self.score_label,
                    self.status_label, self.iou_label]:
            lbl.setFont(data_font)
            lbl.setStyleSheet("color: #e8e8e8;")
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
        self.sequence_label.setText(f"Sequence: {sequence_name or '-'}")
        self.frame_label.setText(f"Frame: {frame_text}")
        self.score_label.setText("Score: -" if score is None else f"Score: {score:.3f}")
        self.status_label.setText(f"Status: {status}")
        self.iou_label.setText("IoU: -" if iou is None else f"IoU: {iou:.3f}")
        self.gate_bar.setVisible(gate_enabled)
        self.gate_bar.set_values(gate_weights if gate_enabled else None)


class GateCurveWidget(QFrame):
    def __init__(self, max_points: int = 200):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumHeight(140)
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
        painter.fillRect(self.rect(), QColor("#2a2a2a"))
        painter.setPen(QPen(QColor("#505050"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        painter.setPen(QColor("#cccccc"))
        painter.drawText(12, 18, "Gate Weights")
        if not self.enabled:
            painter.setPen(QColor("#888888"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Curve Hidden")
            return
        if len(self.rgb_values) < 2:
            painter.setPen(QColor("#888888"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Waiting for gate data...")
            return
        self._draw_series(painter, list(self.rgb_values), QColor(0, 180, 255))
        self._draw_series(painter, list(self.tir_values), QColor(255, 70, 70))
        painter.setPen(QColor(0, 180, 255))
        painter.drawText(16, self.height() - 10, "RGB (Visible)")
        painter.setPen(QColor(255, 70, 70))
        painter.drawText(140, self.height() - 10, "TIR (Thermal)")

    def _draw_series(self, painter: QPainter, values: List[float], color):
        pen = QPen(color, 3)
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


class ScoreTrendWidget(QFrame):
    def __init__(self, max_points: int = 300):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumHeight(140)
        self.full_scores = deque(maxlen=max_points)
        self.full_ious = deque(maxlen=max_points)
        self.baseline_scores = deque(maxlen=max_points)
        self.baseline_ious = deque(maxlen=max_points)
        self.delta_ious = deque(maxlen=max_points)
        self.compare_mode = False
        self.enabled = True

    def push(self, frame_idx: int, full_score, full_iou,
             baseline_score=None, baseline_iou=None, delta_iou=None) -> None:
        self.full_scores.append(float(full_score) if full_score is not None else None)
        self.full_ious.append(float(full_iou) if full_iou is not None else None)
        self.baseline_scores.append(float(baseline_score) if baseline_score is not None else None)
        self.baseline_ious.append(float(baseline_iou) if baseline_iou is not None else None)
        self.delta_ious.append(float(delta_iou) if delta_iou is not None else None)
        self.update()

    def clear(self) -> None:
        self.full_scores.clear()
        self.full_ious.clear()
        self.baseline_scores.clear()
        self.baseline_ious.clear()
        self.delta_ious.clear()
        self.update()

    def set_compare_mode(self, enabled: bool) -> None:
        self.compare_mode = enabled
        self.update()

    def set_enabled_state(self, enabled: bool) -> None:
        self.enabled = enabled
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#2a2a2a"))
        painter.setPen(QPen(QColor("#505050"), 1))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if not self.enabled:
            painter.setPen(QColor("#888888"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Trend Hidden")
            return

        painter.setPen(QColor("#cccccc"))
        painter.drawText(12, 16, "Score & IoU Trend")

        if len(self.full_scores) < 2:
            painter.setPen(QColor("#888888"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Waiting for data...")
            return

        mid_y = self.height() // 2
        score_h = mid_y - 28
        iou_h = self.height() - mid_y - 16
        w = max(1, self.width() - 60)

        full_color = QColor(0, 255, 128)
        base_color = QColor(255, 80, 80)
        iou_full_color = QColor(0, 180, 255)
        iou_base_color = QColor(255, 160, 80)
        delta_pos = QColor(0, 220, 100, 60)
        delta_neg = QColor(255, 90, 90, 60)

        legend_x = self.width() - 170
        painter.setPen(full_color)
        painter.drawText(legend_x, 14, "— Full Score")
        if self.compare_mode:
            painter.setPen(base_color)
            painter.drawText(legend_x + 100, 14, "- - Base Score")

        self._draw_line_series(
            painter, list(self.full_scores), 50, score_h, 24, full_color,
            y_min=0.0, y_max=1.0,
        )
        if self.compare_mode:
            self._draw_line_series(
                painter, list(self.baseline_scores), 50, score_h, 24, base_color,
                y_min=0.0, y_max=1.0, dashed=True,
            )

        painter.setPen(iou_full_color)
        painter.drawText(legend_x, mid_y + 14, "— Full IoU")
        if self.compare_mode:
            painter.setPen(iou_base_color)
            painter.drawText(legend_x + 100, mid_y + 14, "- - Base IoU")

        iou_ys = []
        iou_vals = list(self.full_ious)
        for idx, v in enumerate(iou_vals):
            x = 50 + int(idx * w / max(1, len(iou_vals) - 1))
            y_val = 0.0 if v is None else max(0.0, min(1.0, v))
            y = mid_y + 24 + int((1.0 - y_val) * iou_h)
            iou_ys.append((x, y, v))

        for i in range(1, len(iou_ys)):
            if iou_ys[i - 1][2] is not None and iou_ys[i][2] is not None:
                pen = QPen(iou_full_color, 3)
                painter.setPen(pen)
                painter.drawLine(iou_ys[i - 1][0], iou_ys[i - 1][1],
                                 iou_ys[i][0], iou_ys[i][1])

        if self.compare_mode:
            base_ys = []
            base_vals = list(self.baseline_ious)
            for idx, v in enumerate(base_vals):
                x = 50 + int(idx * w / max(1, len(base_vals) - 1))
                y_val = 0.0 if v is None else max(0.0, min(1.0, v))
                y = mid_y + 24 + int((1.0 - y_val) * iou_h)
                base_ys.append((x, y, v))

            for i in range(1, len(base_ys)):
                if base_ys[i - 1][2] is not None and base_ys[i][2] is not None:
                    pen = QPen(iou_base_color, 3, Qt.DashLine)
                    painter.setPen(pen)
                    painter.drawLine(base_ys[i - 1][0], base_ys[i - 1][1],
                                     base_ys[i][0], base_ys[i][1])

            for i in range(len(base_ys)):
                fv = iou_ys[i][2]
                bv = base_ys[i][2]
                if fv is not None and bv is not None:
                    fy = iou_ys[i][1]
                    by_y = base_ys[i][1]
                    fx = iou_ys[i][0]
                    delta_h = abs(fy - by_y)
                    if delta_h > 1:
                        if fv >= bv:
                            painter.fillRect(QRect(fx - 1, fy, 3, delta_h), delta_pos)
                        else:
                            painter.fillRect(QRect(fx - 1, by_y, 3, delta_h), delta_neg)

        score_ys = []
        score_vals = list(self.full_scores)
        for idx, v in enumerate(score_vals):
            x = 50 + int(idx * w / max(1, len(score_vals) - 1))
            y_val = 0.0 if v is None else max(0.0, min(1.0, v))
            y = 24 + int((1.0 - y_val) * score_h)
            score_ys.append((x, y, v))
        for i in range(1, len(score_ys)):
            if score_ys[i - 1][2] is not None and score_ys[i][2] is not None:
                pen = QPen(full_color, 3)
                painter.setPen(pen)
                painter.drawLine(score_ys[i - 1][0], score_ys[i - 1][1],
                                 score_ys[i][0], score_ys[i][1])

        if self.compare_mode:
            base_sc = []
            for idx, v in enumerate(list(self.baseline_scores)):
                x = 50 + int(idx * w / max(1, len(self.baseline_scores) - 1))
                y_val = 0.0 if v is None else max(0.0, min(1.0, v))
                y = 24 + int((1.0 - y_val) * score_h)
                base_sc.append((x, y, v))
            for i in range(1, len(base_sc)):
                if base_sc[i - 1][2] is not None and base_sc[i][2] is not None:
                    pen = QPen(base_color, 3)
                    painter.setPen(pen)
                    painter.drawLine(base_sc[i - 1][0], base_sc[i - 1][1],
                                     base_sc[i][0], base_sc[i][1])

        painter.setPen(QColor("#888888"))
        painter.drawText(14, mid_y + 12, "0.0")
        painter.drawText(14, mid_y + iou_h + 24, "1.0")
        painter.drawText(14, 36, "1.0")
        painter.drawText(14, 24 + score_h, "0.0")

    def _draw_line_series(self, painter, values, x_start, height, y_start, color,
                          y_min=0.0, y_max=1.0, dashed=False):
        w = max(1, self.width() - x_start - 10)
        points = []
        for idx, value in enumerate(values):
            x = x_start + int(idx * w / max(1, len(values) - 1))
            if value is None:
                continue
            clamped = max(y_min, min(y_max, value))
            y = y_start + int((1.0 - clamped) * height)
            points.append((x, y))
        style = Qt.DashLine if dashed else Qt.SolidLine
        pen = QPen(color, 3, style)
        painter.setPen(pen)
        for i in range(1, len(points)):
            painter.drawLine(points[i - 1][0], points[i - 1][1],
                             points[i][0], points[i][1])
