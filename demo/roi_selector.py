from __future__ import annotations

from PyQt5.QtCore import Qt, QRect
from PyQt5.QtGui import QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QDialog, QLabel, QPushButton, QVBoxLayout


class RoiSelectorDialog(QDialog):
    def __init__(self, pixmap: QPixmap):
        super().__init__()
        self.setWindowTitle("Select ROI")
        self.label = _RoiLabel(pixmap)
        self.confirm_button = QPushButton("Confirm")
        self.confirm_button.clicked.connect(self.accept)
        layout = QVBoxLayout(self)
        layout.addWidget(self.label)
        layout.addWidget(self.confirm_button)

    def get_bbox(self):
        rect = self.label.selection_rect
        if rect is None or rect.width() <= 0 or rect.height() <= 0:
            return None
        return [rect.x(), rect.y(), rect.width(), rect.height()]


class _RoiLabel(QLabel):
    def __init__(self, pixmap: QPixmap):
        super().__init__()
        self.setPixmap(pixmap)
        self.selection_rect = None
        self._start = None
        self._end = None

    def mousePressEvent(self, event):
        self._start = event.pos()
        self._end = event.pos()
        self.update()

    def mouseMoveEvent(self, event):
        if self._start is None:
            return
        self._end = event.pos()
        self.update()

    def mouseReleaseEvent(self, event):
        self._end = event.pos()
        self.selection_rect = QRect(self._start, self._end).normalized()
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._start is None or self._end is None:
            return
        painter = QPainter(self)
        painter.setPen(QPen(Qt.green, 2))
        painter.drawRect(QRect(self._start, self._end).normalized())
