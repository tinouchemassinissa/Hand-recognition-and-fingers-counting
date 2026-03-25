from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QComboBox
from PySide6.QtCore import Signal

class CameraControlsPanel(QWidget):
    start_requested = Signal(int)
    stop_requested = Signal()
    capture_requested = Signal()
    
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        
        title = QLabel("Camera Controls")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        
        cam_layout = QHBoxLayout()
        cam_layout.addWidget(QLabel("Camera:"))
        self.cam_combo = QComboBox()
        self.cam_combo.addItems(["Auto (Config Default)", "0", "1", "2", "3"])
        cam_layout.addWidget(self.cam_combo)
        
        self.start_btn = QPushButton("Start Stream")
        self.stop_btn = QPushButton("Stop Stream")
        self.capture_btn = QPushButton("Capture Image")
        
        self.start_btn.setStyleSheet("background-color: #1b5e20; color: #ffffff; padding: 8px; border-radius: 4px;")
        self.stop_btn.setStyleSheet("background-color: #b71c1c; color: #ffffff; padding: 8px; border-radius: 4px;")
        self.capture_btn.setStyleSheet("background-color: #0d47a1; color: #ffffff; padding: 14px; font-weight: bold; border-radius: 6px; margin-top: 12px;")
        
        self.start_btn.clicked.connect(self._on_start)
        self.stop_btn.clicked.connect(self.stop_requested)
        self.capture_btn.clicked.connect(self.capture_requested)
        
        self.set_running_state(False)
        
        layout.addWidget(title)
        layout.addLayout(cam_layout)
        layout.addWidget(self.start_btn)
        layout.addWidget(self.stop_btn)
        layout.addWidget(self.capture_btn)
        layout.addStretch()
        
        self.setLayout(layout)
        
    def _on_start(self):
        idx_text = self.cam_combo.currentText()
        if idx_text.startswith("Auto"):
            self.start_requested.emit(-1)
        else:
            self.start_requested.emit(int(idx_text))
            
    def set_running_state(self, running: bool):
        self.start_btn.setEnabled(not running)
        self.stop_btn.setEnabled(running)
        self.cam_combo.setEnabled(not running)
