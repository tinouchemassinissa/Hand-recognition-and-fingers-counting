import sys, cv2, time, subprocess
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QLabel, QPushButton, QFrame, QFormLayout, QComboBox)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
import numpy as np

from trackers.hand_tracker import HandTracker
from core.asl_interpreter import ASLInterpreter

class SignLanguageApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Sign Language Translator & Synthesizer")
        self.resize(1100, 700)
        self.setStyleSheet("""
            QMainWindow { background: #0e0e18; }
            QWidget { font-family: 'Segoe UI'; font-size: 14px; color: #fff; }
            QFrame { background: #1a1a2e; border-radius: 8px; border: 1px solid #333; }
            QLabel { border: none; background: transparent; }
            QComboBox { background: #333; color: #fff; padding: 6px; border-radius: 4px; }
            QComboBox QAbstractItemView { background: #333; color: #fff; }
        """)

        self.hand_tracker = HandTracker()
        self.interpreter = ASLInterpreter()
        self.cap = None

        self.transcript = ""
        self.current_sign = None
        self.sign_frames_held = 0
        
        self.fps = 0.0
        self.last_tick = time.time()
        
        # Holographic Buttons
        # Dict: name -> [x, y, w, h, color_tuple, hover_frames]
        self.holo_buttons = {
            "🗣️ Speak": [10, 10, 120, 50, (0, 255, 100), 0],
            "🗑️ Clear": [140, 10, 120, 50, (0, 100, 255), 0],
        }

        self._build_ui()
        self._probe_cameras()
        
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    def _async_speak(self, text):
        if not text.strip(): return
        cmd = f"Add-Type -AssemblyName System.speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')"
        subprocess.Popen(["powershell", "-Command", cmd], creationflags=subprocess.CREATE_NO_WINDOW)

    def _build_ui(self):
        root = QHBoxLayout()
        cw = QWidget(); cw.setLayout(root)
        self.setCentralWidget(cw)

        # ── LEFT: Sandbox Feed ──
        left_layout = QVBoxLayout()
        left_layout.addWidget(QLabel("<b style='color:#7ecbff;font-size:16px;'>📸 Live Translator Feed</b>"))
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background:#000; border-radius:8px;")
        left_layout.addWidget(self.video_label, stretch=1)
        
        # Transcript Bar
        self.transcript_lbl = QLabel("Transcript: ")
        self.transcript_lbl.setWordWrap(True)
        self.transcript_lbl.setStyleSheet("font-size:24px; color:#00e676; padding:10px; background:#111; border-radius:8px;")
        left_layout.addWidget(self.transcript_lbl)
        
        root.addLayout(left_layout, stretch=3)

        # ── RIGHT: Side Panel ──
        right_layout = QVBoxLayout()
        right_layout.setSpacing(15)

        c1 = QFrame(); f1 = QFormLayout(c1)
        f1.addRow(QLabel("<b style='color:#00e676;font-size:16px;'>📊 Analytics</b>"))
        self.lbl_sign = QLabel("<b>--</b>")
        self.lbl_sign.setStyleSheet("font-size:48px; color:#ffeb3b;")
        f1.addRow(self.lbl_sign)
        self.lbl_fps = QLabel("FPS: --")
        self.lbl_fps.setStyleSheet("font-size:14px; color:#aaa;")
        f1.addRow(self.lbl_fps)
        right_layout.addWidget(c1)
        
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
            if not cap.isOpened(): cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ok, f = cap.read(); cap.release()
                if ok and f is not None:
                    self.cam_combo.addItem(f"Camera {i}")
        self.cam_combo.blockSignals(False)
        if self.cam_combo.count() > 0: self._switch_camera(0)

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

        frame = cv2.flip(frame, 1) # Mirror

        now = time.time()
        self.fps = 1.0 / (now - self.last_tick) if (now - self.last_tick) > 0 else 0.0
        self.last_tick = now

        pipeline_frame, hands_data = self.hand_tracker.process_frame(frame)
        
        # Draw Holographic Buttons
        for name, data in self.holo_buttons.items():
            bx, by, bw, bh, col, hframes = data
            cv2.rectangle(pipeline_frame, (bx, by), (bx+bw, by+bh), col, 2)
            cv2.putText(pipeline_frame, name.split()[1], (bx+10, by+30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

        detected_sign = None

        if len(hands_data) > 0:
            hand = hands_data[0]
            detected_sign = self.interpreter.interpret(hand)
            
            # Hover detection
            lm_list = hand["lms"]
            ix, iy = lm_list[8][1], lm_list[8][2]
            
            for name, data in self.holo_buttons.items():
                bx, by, bw, bh, col, hframes = data
                if bx < ix < bx+bw and by < iy < by+bh:
                    hframes += 1
                    fill = int(bw * (hframes / 30.0))
                    cv2.rectangle(pipeline_frame, (bx, by), (bx+fill, by+bh), col, -1)
                    if hframes >= 30: # Trigger Click
                        hframes = -15
                        if "Speak" in name:
                            self._async_speak(self.transcript)
                        elif "Clear" in name:
                            self.transcript = ""
                else:
                    hframes = max(0, hframes - 1)
                self.holo_buttons[name][5] = hframes
                        
        # ── Temporal Stabilization (Must hold sign for 20 frames / ~0.7s) ──
        if detected_sign is not None:
            if detected_sign == self.current_sign:
                self.sign_frames_held += 1
                if self.sign_frames_held == 20: # Lock it in!
                    if detected_sign == " SPACE ":
                        # Only add space if last char isn't space
                        if not self.transcript.endswith(" "):
                            self.transcript += " "
                    else:
                        self.transcript += detected_sign
            else:
                self.current_sign = detected_sign
                self.sign_frames_held = 1
        else:
            self.current_sign = None
            self.sign_frames_held = 0

        # Render UI
        self.lbl_sign.setText(f"<b>{detected_sign if detected_sign else '--'}</b>")
        self.lbl_fps.setText(f"FPS: {self.fps:.0f}")
        self.transcript_lbl.setText(f"Transcript: {self.transcript}")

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
    win = SignLanguageApp()
    win.show()
    sys.exit(app.exec())
