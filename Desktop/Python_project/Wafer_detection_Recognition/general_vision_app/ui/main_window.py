import sys
import cv2
import numpy as np
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                               QLabel, QPushButton, QFrame, QSpinBox, QFormLayout, 
                               QDoubleSpinBox, QComboBox)
from PySide6.QtCore import Qt, QThread, Signal, Slot, QPoint, QRect, QTimer
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor, QMouseEvent

from core.camera_worker import CameraWorker
from core.tracker import ObjectTracker
from core.analyzer import VisionAnalyzer


class DrawableLabel(QLabel):
    """Video label that supports click-drag bounding box selection."""
    selection_made = Signal(tuple)

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 480)
        self.setStyleSheet("background-color: #0a0a14; border-radius: 6px;")
        self._origin = QPoint()
        self._end = QPoint()
        self._drawing = False

    def mousePressEvent(self, ev: QMouseEvent):
        if ev.button() == Qt.LeftButton:
            self._origin = ev.pos()
            self._drawing = True

    def mouseMoveEvent(self, ev: QMouseEvent):
        if self._drawing:
            self._end = ev.pos()
            self.update()

    def mouseReleaseEvent(self, ev: QMouseEvent):
        if ev.button() == Qt.LeftButton and self._drawing:
            self._end = ev.pos()
            self._drawing = False
            self.update()
            rect = QRect(self._origin, self._end).normalized()
            if self.pixmap() and rect.width() > 15 and rect.height() > 15:
                pm = self.pixmap()
                ox = (self.width() - pm.width()) // 2
                oy = (self.height() - pm.height()) // 2
                self.selection_made.emit((
                    rect.x() - ox, rect.y() - oy, rect.width(), rect.height()
                ))

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self._drawing:
            p = QPainter(self)
            p.setPen(QPen(QColor(0, 255, 100), 2, Qt.DashLine))
            p.drawRect(QRect(self._origin, self._end).normalized())


class MainWindow(QMainWindow):
    request_camera = Signal(int)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vision Tracker Pro")
        self.resize(1100, 680)
        self._apply_theme()

        self.tracker = ObjectTracker()
        self.analyzer = VisionAnalyzer()
        self.last_frame = None

        self._build_ui()
        self._wire_backend()

    def _apply_theme(self):
        self.setStyleSheet("""
            QMainWindow { background: #0e0e18; }
            QWidget { font-family: 'Segoe UI'; font-size: 13px; color: #d4d4dc; }
            QFrame#card { background: #181828; border-radius: 10px; 
                          border: 1px solid #2a2a44; padding: 8px; }
            QLabel { border: none; background: transparent; }
            QPushButton { background: #1a5fb4; color: white; padding: 10px 16px;
                          font-weight: 600; border-radius: 6px; border: none; }
            QPushButton:hover { background: #2876d4; }
            QPushButton#danger { background: #c0392b; }
            QPushButton#danger:hover { background: #e74c3c; }
            QComboBox { background: #222238; color: white; padding: 7px;
                        border-radius: 5px; border: 1px solid #3a3a55; }
            QComboBox QAbstractItemView { background: #1c1c30; color: white; }
            QSpinBox, QDoubleSpinBox { background: #222238; color: white; 
                        padding: 5px; border-radius: 4px; border: 1px solid #3a3a55; }
        """)

    def _build_ui(self):
        root = QHBoxLayout()
        cw = QWidget()
        cw.setLayout(root)
        self.setCentralWidget(cw)

        # Left — video feed
        left = QVBoxLayout()
        hdr = QLabel("<span style='font-size:15px; font-weight:bold; color:#7ecbff;'>"
                     "🎬 Live Feed</span> &nbsp; <span style='color:#888;'>"
                     "Click & drag to select an object</span>")
        left.addWidget(hdr)

        self.video = DrawableLabel()
        self.video.selection_made.connect(self._on_select)
        left.addWidget(self.video, stretch=1)
        root.addLayout(left, stretch=3)

        # Right — controls
        right = QVBoxLayout()
        right.setSpacing(12)

        # Status
        self.status_lbl = QLabel("⏳ Starting camera...")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet("color: #ffa726; font-weight: bold; font-size: 14px; padding: 6px;")
        right.addWidget(self.status_lbl)

        # Results card
        card1 = QFrame()
        card1.setObjectName("card")
        fl1 = QFormLayout(card1)
        fl1.addRow(QLabel("<b style='color:#7ecbff; font-size:14px;'>📊 Analysis</b>"))
        self.shape_val = QLabel("—")
        self.color_val = QLabel("—")
        self.dist_val = QLabel("—")
        for lbl in (self.shape_val, self.color_val, self.dist_val):
            lbl.setStyleSheet("font-weight: bold; font-size: 14px; color: #e0e0e0;")
        fl1.addRow("Shape:", self.shape_val)
        fl1.addRow("Color:", self.color_val)
        fl1.addRow("Distance:", self.dist_val)
        right.addWidget(card1)

        # Camera + calibration card
        card2 = QFrame()
        card2.setObjectName("card")
        fl2 = QFormLayout(card2)
        fl2.addRow(QLabel("<b style='color:#7ecbff; font-size:14px;'>⚙️ Settings</b>"))

        self.cam_combo = QComboBox()
        self.cam_combo.addItem("Scanning for cameras...")
        self.cam_combo.setEnabled(False)
        self.cam_combo.currentIndexChanged.connect(self._on_cam_change)
        fl2.addRow("Camera:", self.cam_combo)

        self.focal_spin = QSpinBox()
        self.focal_spin.setRange(100, 3000)
        self.focal_spin.setValue(600)
        self.focal_spin.valueChanged.connect(self._on_cal)
        fl2.addRow("Focal Len (px):", self.focal_spin)

        self.width_spin = QDoubleSpinBox()
        self.width_spin.setRange(0.1, 500.0)
        self.width_spin.setValue(10.0)
        self.width_spin.setSuffix(" cm")
        self.width_spin.valueChanged.connect(self._on_cal)
        fl2.addRow("Object Width:", self.width_spin)
        right.addWidget(card2)

        # Buttons
        self.reset_btn = QPushButton("🔄 Reset Track")
        self.reset_btn.setObjectName("danger")
        self.reset_btn.clicked.connect(self._reset_track)
        right.addWidget(self.reset_btn)

        right.addStretch()
        root.addLayout(right, stretch=1)

    def _wire_backend(self):
        self.cam_thread = QThread()
        self.cam_worker = CameraWorker()
        self.cam_worker.moveToThread(self.cam_thread)

        # Connect signals
        self.cam_thread.started.connect(lambda: self.cam_worker.probe_cameras([0, 1, 2, 3]))
        self.cam_worker.available_cameras.connect(self._populate_cameras)
        self.cam_worker.frame_ready.connect(self._on_frame)
        self.cam_worker.camera_opened.connect(self._on_cam_ok)
        self.cam_worker.camera_failed.connect(self._on_cam_fail)
        self.request_camera.connect(self.cam_worker.request_camera)

        self.cam_thread.start()

    @Slot(list)
    def _populate_cameras(self, indices: list):
        """Called once after probing. Populate dropdown and auto-start the first valid one."""
        self.cam_combo.blockSignals(True)
        self.cam_combo.clear()
        if not indices:
            self.cam_combo.addItem("No cameras found")
            self.status_lbl.setText("❌ No working cameras detected. Connect a webcam and restart.")
            self.status_lbl.setStyleSheet("color:#e53935; font-weight:bold; font-size:14px; padding:6px;")
            self.cam_combo.blockSignals(False)
            return

        for idx in indices:
            self.cam_combo.addItem(f"Camera {idx}")
        self.cam_combo.setEnabled(True)
        self.cam_combo.blockSignals(False)

        # Auto-start with first valid camera
        self.cam_worker._camera_index = indices[0]
        QTimer.singleShot(100, self.cam_worker.run)

    @Slot(int)
    def _on_cam_ok(self, idx: int):
        self.status_lbl.setText(f"✅ Camera {idx} active. Draw a box to track an object.")
        self.status_lbl.setStyleSheet("color:#66bb6a; font-weight:bold; font-size:14px; padding:6px;")

    @Slot(str)
    def _on_cam_fail(self, msg: str):
        self.status_lbl.setText(f"⚠️ {msg}")
        self.status_lbl.setStyleSheet("color:#ffa726; font-weight:bold; font-size:14px; padding:6px;")

    @Slot(int)
    def _on_cam_change(self, combo_idx: int):
        text = self.cam_combo.currentText()
        if text.startswith("Camera "):
            hw_idx = int(text.split(" ")[1])
            self.request_camera.emit(hw_idx)
            self.tracker.reset()

    @Slot(tuple)
    def _on_select(self, bbox):
        if self.last_frame is not None:
            self.tracker.start_tracking(self.last_frame, bbox)
            self.status_lbl.setText("🎯 Tracking locked! Move the object to test.")
            self.status_lbl.setStyleSheet("color:#66bb6a; font-weight:bold; font-size:14px; padding:6px;")

    def _reset_track(self):
        self.tracker.reset()
        self.shape_val.setText("—")
        self.color_val.setText("—")
        self.dist_val.setText("—")
        self.status_lbl.setText("🔄 Track cleared. Draw a new box to begin.")
        self.status_lbl.setStyleSheet("color:#7ecbff; font-weight:bold; font-size:14px; padding:6px;")

    def _on_cal(self):
        self.analyzer.set_calibration(self.focal_spin.value(), self.width_spin.value())

    @Slot(np.ndarray)
    def _on_frame(self, frame: np.ndarray):
        self.last_frame = frame.copy()
        vis = frame.copy()

        if self.tracker.tracking:
            ok, bbox = self.tracker.update(frame)
            if ok:
                x, y, w, h = bbox
                # Green tracking rectangle
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 80), 2)
                # Corner accents
                L = min(w, h) // 4
                for cx, cy in [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]:
                    dx = L if cx == x else -L
                    dy = L if cy == y else -L
                    cv2.line(vis, (cx, cy), (cx + dx, cy), (0, 255, 255), 3)
                    cv2.line(vis, (cx, cy), (cx, cy + dy), (0, 255, 255), 3)

                m = self.analyzer.analyze_roi(frame, bbox)

                # On-frame labels
                cv2.putText(vis, f"{m['shape']}", (x, y - 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(vis, f"{m['color']}", (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                cv2.putText(vis, f"{m['distance']:.1f} cm", (x, y + h + 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)

                self.shape_val.setText(m["shape"])
                self.color_val.setText(m["color"])
                self.dist_val.setText(f"{m['distance']:.1f} cm")
            else:
                self.status_lbl.setText("⚠️ Tracking lost — draw a new box.")
                self.status_lbl.setStyleSheet("color:#ffa726; font-weight:bold; font-size:14px; padding:6px;")
                self.tracker.reset()

        # Convert & display
        rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888)
        self.video.setPixmap(
            QPixmap.fromImage(qimg).scaled(
                self.video.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def closeEvent(self, ev):
        self.cam_worker.stop()
        self.cam_thread.quit()
        self.cam_thread.wait(3000)
        ev.accept()
