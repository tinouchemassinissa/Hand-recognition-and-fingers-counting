import cv2
import numpy as np
from PySide6.QtWidgets import QWidget, QHBoxLayout, QLabel
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap


class ThumbnailStrip(QWidget):
    """Shows the last N detected object crops as small thumbnails."""

    def __init__(self, max_items=5, thumb_size=64):
        super().__init__()
        self.max_items = max_items
        self.thumb_size = thumb_size
        self.items = []

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.labels = []
        for _ in range(max_items):
            lbl = QLabel()
            lbl.setFixedSize(thumb_size, thumb_size)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("background:#1a1a2e; border:1px solid #333; border-radius:4px;")
            layout.addWidget(lbl)
            self.labels.append(lbl)

    def add_detection(self, frame: np.ndarray, bbox, label: str):
        """Crop the detected object and add to the strip."""
        x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if x2 - x1 < 5 or y2 - y1 < 5:
            return
        crop = frame[y1:y2, x1:x2].copy()
        self.items.append((crop, label))
        if len(self.items) > self.max_items:
            self.items = self.items[-self.max_items:]
        self._refresh()

    def _refresh(self):
        for i, lbl in enumerate(self.labels):
            if i < len(self.items):
                crop, label = self.items[-(i + 1)]  # newest first
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                rgb = cv2.resize(rgb, (self.thumb_size, self.thumb_size))
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
                lbl.setPixmap(QPixmap.fromImage(qimg))
                lbl.setToolTip(label)
            else:
                lbl.clear()
                lbl.setToolTip("")
