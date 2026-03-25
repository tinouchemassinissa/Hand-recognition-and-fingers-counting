import sys, cv2, time
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QLabel, QPushButton, QFrame, QFormLayout, QComboBox)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
import numpy as np

# Import our custom lightweight trackers
from trackers.hand_tracker import HandTracker
from trackers.box_tracker import BoxTracker

class VisionCounterWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Finger & Object Counter - CPU Optimized")
        self.resize(1000, 650)
        self.setStyleSheet("""
            QMainWindow { background: #0e0e18; }
            QWidget { font-family: 'Segoe UI'; font-size: 14px; color: #fff; }
            QFrame { background: #1a1a2e; border-radius: 8px; border: 1px solid #333; }
            QLabel { border: none; background: transparent; }
            QComboBox { background: #333; color: #fff; padding: 6px; border-radius: 4px; }
            QComboBox QAbstractItemView { background: #333; color: #fff; }
        """)

        # Initialize engines
        self.hand_tracker = HandTracker()
        self.box_tracker = BoxTracker()
        
        self.cap = None
        self.frame_count = 0
        self.last_tick = time.time()
        self.fps = 0.0

        # Caches to prevent UI lag
        self.total_fingers = 0
        self.total_objects = 0
        self.display_frame = None

        self._build_ui()
        self._probe_cameras()
        
        # UI loop
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33) # Aim for ~30 FPS

    def _build_ui(self):
        root = QHBoxLayout()
        cw = QWidget(); cw.setLayout(root)
        self.setCentralWidget(cw)

        # ── LEFT: Video Feed ──
        left_layout = QVBoxLayout()
        left_layout.addWidget(QLabel("<b style='color:#7ecbff;font-size:16px;'>📸 Live Counter Feed</b>"))
        
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background:#000; border-radius:8px;")
        left_layout.addWidget(self.video_label, stretch=1)
        root.addLayout(left_layout, stretch=3)

        # ── RIGHT: Side Panel ──
        right_layout = QVBoxLayout()
        right_layout.setSpacing(15)

        # Output Card
        c1 = QFrame(); f1 = QFormLayout(c1)
        f1.addRow(QLabel("<b style='color:#00e676;font-size:16px;'>📊 Live Analytics</b>"))
        
        self.lbl_fingers = QLabel("Fingers: <b>0</b>")
        self.lbl_fingers.setStyleSheet("font-size:32px; color:#ffeb3b;")
        f1.addRow(self.lbl_fingers)
        
        self.lbl_objects = QLabel("Objects: <b>0</b>")
        self.lbl_objects.setStyleSheet("font-size:24px; color:#ff9800;")
        f1.addRow(self.lbl_objects)
        
        self.lbl_fps = QLabel("FPS: --")
        self.lbl_fps.setStyleSheet("font-size:14px; color:#aaa;")
        f1.addRow(self.lbl_fps)
        right_layout.addWidget(c1)

        # Settings Card
        c2 = QFrame(); f2 = QFormLayout(c2)
        f2.addRow(QLabel("<b style='color:#7ecbff;font-size:16px;'>⚙️ Settings</b>"))
        self.cam_combo = QComboBox()
        self.cam_combo.currentIndexChanged.connect(self._switch_camera)
        f2.addRow("Select Camera:", self.cam_combo)
        right_layout.addWidget(c2)

        right_layout.addStretch()
        root.addLayout(right_layout, stretch=1)

    def _probe_cameras(self):
        self.cam_combo.blockSignals(True)
        for i in range(4):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ok, f = cap.read()
                cap.release()
                if ok and f is not None:
                    self.cam_combo.addItem(f"Camera {i}")
        self.cam_combo.blockSignals(False)
        if self.cam_combo.count() > 0:
            self._switch_camera(0)

    def _switch_camera(self, idx):
        txt = self.cam_combo.itemText(idx)
        cam_idx = int(txt.split()[1])
        if self.cap: self.cap.release()
        self.cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
        if not self.cap.isOpened(): self.cap = cv2.VideoCapture(cam_idx)

    def _tick(self):
        if not self.cap or not self.cap.isOpened(): return
        ok, frame = self.cap.read()
        if not ok or frame is None: return

        # Calculate true FPS
        now = time.time()
        dt = now - self.last_tick
        self.fps = 1.0 / dt if dt > 0 else 0.0
        self.last_tick = now
        self.frame_count += 1
        
        # Frame pipeline. To prevent lag, YOLO runs every 3 frames, MediaPipe runs every frame.
        pipeline_frame = frame.copy()

        # 1. MediaPipe Hand Tracker (Ultra Light, Runs every frame)
        pipeline_frame, fingers = self.hand_tracker.process_frame(pipeline_frame)
        self.total_fingers = fingers

        # 2. YOLO Object Tracker (Time-Sliced cache)
        if self.frame_count % 3 == 0:
            self.cached_boxes, self.total_objects = self.box_tracker.process_frame(pipeline_frame)
            
        # Blend cached YOLO boxes gracefully onto live 30FPS feed
        for (x1, y1, x2, y2, name) in getattr(self, 'cached_boxes', []):
            cv2.rectangle(pipeline_frame, (x1, y1), (x2, y2), (0, 150, 255), 2)
            t = f"{name}"
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(pipeline_frame, (x1, max(0, y1 - th - 5)), (x1 + tw + 4, y1), (0, 150, 255), -1)
            cv2.putText(pipeline_frame, t, (x1 + 2, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                
        # Update Text UI
        self.lbl_fingers.setText(f"Fingers: <b>{self.total_fingers}</b>")
        self.lbl_objects.setText(f"Objects: <b>{self.total_objects}</b>")
        self.lbl_fps.setText(f"FPS: {self.fps:.0f}")

        # Scale and render Video UI
        rgb = cv2.cvtColor(pipeline_frame, cv2.COLOR_BGR2RGB)
        fh, fw, ch = rgb.shape
        qimg = QImage(rgb.data, fw, fh, ch * fw, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(pixmap)

    def closeEvent(self, event):
        self.timer.stop()
        if self.cap: self.cap.release()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = VisionCounterWindow()
    win.show()
    sys.exit(app.exec())
