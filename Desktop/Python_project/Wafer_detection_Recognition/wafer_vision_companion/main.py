import sys
import logging
import cv2
from PySide6.QtWidgets import QApplication, QMainWindow, QLabel, QVBoxLayout, QHBoxLayout, QWidget, QFrame
from PySide6.QtCore import QThread, Signal, Slot, Qt
from PySide6.QtGui import QImage, QPixmap

from src.services.config_service import ConfigService
from src.services.logging_service import LoggingService
from src.services.capture_service import CaptureService

from src.camera.frame_worker import FrameWorker
from src.app.processing_coordinator import ProcessingCoordinator

from src.app.widgets.camera_controls_panel import CameraControlsPanel
from src.app.widgets.status_panel import StatusPanel
from src.app.widgets.analysis_panel import AnalysisPanel
from src.app.widgets.log_panel import LogPanel
from src.app.styles import APP_STYLE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class WaferVisionApp(QMainWindow):
    start_camera_signal = Signal(int, list)

    def __init__(self, config_service: ConfigService):
        super().__init__()
        self.config_service = config_service
        self.setWindowTitle("Wafer Vision Companion - Professional Mode")
        self.resize(1150, 750)
        
        # Instantiate IO Services
        self.logging_svc = LoggingService(self.config_service.config)
        self.capture_svc = CaptureService(self.config_service.config)
        
        # Initialize Architecture
        self.worker = FrameWorker()
        self.worker_thread = QThread()
        self.worker.moveToThread(self.worker_thread)
        self.coordinator = ProcessingCoordinator(self.config_service)
        
        # UI Assembly Core Layouts
        central_widget = QWidget()
        main_layout = QHBoxLayout()
        
        left_layout = QVBoxLayout()
        self.preview_label = QLabel("Camera Offline")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setMinimumSize(640, 480)
        self.preview_label.setStyleSheet("background-color: #0b0b12; color: #fff; font-size: 18px; border-radius: 6px;")
        
        self.log_panel = LogPanel()
        
        left_layout.addWidget(self.preview_label, stretch=1)
        left_layout.addWidget(self.log_panel)
        
        right_layout = QVBoxLayout()
        right_layout.setSpacing(10)
        
        def wrap_frame(widget):
            frame = QFrame()
            l = QVBoxLayout()
            l.setContentsMargins(0,0,0,0)
            l.addWidget(widget)
            frame.setLayout(l)
            return frame
            
        self.cam_ctrl = CameraControlsPanel()
        self.status_ctrl = StatusPanel()
        self.analysis_ctrl = AnalysisPanel()
        
        right_layout.addWidget(wrap_frame(self.cam_ctrl))
        right_layout.addWidget(wrap_frame(self.status_ctrl))
        right_layout.addWidget(wrap_frame(self.analysis_ctrl))
        right_layout.addStretch()
        
        main_layout.addLayout(left_layout, stretch=2)
        main_layout.addLayout(right_layout, stretch=1)
        
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)
        
        # Event Routing and Dispatches
        self.start_camera_signal.connect(self.worker.start_camera)
        
        self.cam_ctrl.start_requested.connect(self.trigger_camera_start)
        self.cam_ctrl.stop_requested.connect(self.worker.stop_camera)
        self.cam_ctrl.capture_requested.connect(self.trigger_capture)
        
        self.worker.frame_ready.connect(self.coordinator.process_frame)
        self.worker.status_changed.connect(self.cam_ctrl.set_running_state)
        
        self.coordinator.frame_processed.connect(self.update_display)
        
        self.worker_thread.start()
        
        self.last_state_cache = None
        self.log_panel.append_log("Application initialized successfully. Awaiting hardware allocation.")

    @Slot(int)
    def trigger_camera_start(self, idx: int):
        cam_config = self.config_service.get_section("camera")
        if idx == -1:
            idx = cam_config.get("default_index", 0)
        fallbacks = cam_config.get("fallback_indices", [])
        
        self.log_panel.append_log(f"Attempting secure camera start targeting index [{idx}]...")
        self.start_camera_signal.emit(idx, fallbacks)

    @Slot()
    def trigger_capture(self):
        if not self.last_state_cache:
            self.log_panel.append_log("Warning: Rejected capture command. Sequence is offline.")
            return
            
        out_frame, raw_frame, det, geo, col, scene = self.last_state_cache
        cam_idx = self.worker.camera_manager.current_index
        
        # Save Frames
        record = self.capture_svc.save_capture(
            raw_frame=raw_frame,
            overlay_frame=out_frame,
            camera_index=cam_idx,
            det=det, geo=geo, col=col, scene=scene,
            save_overlay=self.config_service.config.get("storage", {}).get("save_overlay_default", True)
        )
        
        # Log Metrics
        success = self.logging_svc.append_capture_log(record)
        
        if success:
            self.log_panel.append_log(f"Capture logged securely. Matrix saved to: {record.raw_image_path}")
        else:
            self.log_panel.append_log("Error: Logging operation failed. Target storage unavailable.")

    @Slot(object, object, object, object, object, object)
    def update_display(self, out_frame, raw_frame, det_result, geo_result, col_result, scene_result):
        # Cache memory securely
        self.last_state_cache = (out_frame, raw_frame, det_result, geo_result, col_result, scene_result)
        
        # Pixmap Transformation
        rgb_image = cv2.cvtColor(out_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        q_img = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
        self.preview_label.setPixmap(QPixmap.fromImage(q_img).scaled(
            self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            
        # Broadcast Analytics
        self.status_ctrl.update_status(scene_result)
        self.analysis_ctrl.update_metrics(det_result, col_result)

    def closeEvent(self, event):
        logging.info("Tearing down PySide6 workers safely prioritizing resource release.")
        self.worker.stop_camera()
        self.worker_thread.quit()
        self.worker_thread.wait()
        event.accept()

def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLE)
    
    config_service = ConfigService("config/app_config.json")
    
    window = WaferVisionApp(config_service)
    window.setWindowTitle("Wafer Vision Companion - Professional Mode")
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
