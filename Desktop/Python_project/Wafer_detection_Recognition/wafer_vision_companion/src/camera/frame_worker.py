import time
import logging
from typing import Optional, List
import numpy as np

from PySide6.QtCore import QObject, Signal, QThread, Slot
from src.camera.camera_manager import CameraManager

class FrameWorker(QObject):
    """
    QObject worker designed to be moved to a QThread.
    Responsible for fetching frames from CameraManager and emitting them.
    Follows proper PySide6 Signal/Slot paradigms to resolve lifecycle issues.
    """
    
    # Define signals
    frame_ready = Signal(np.ndarray)
    error_occurred = Signal(str)
    status_changed = Signal(bool) # True = Running, False = Stopped
    
    def __init__(self, camera_manager: Optional[CameraManager] = None):
        super().__init__()
        self.camera_manager = camera_manager or CameraManager()
        self._is_running = False
        self._target_fps = 30
        self._frame_delay = 1.0 / self._target_fps

    @Slot(int, list)
    def start_camera(self, index: int, fallbacks: list):
        """Slot to start the camera loop from another thread."""
        if self._is_running:
            return
            
        success = self.camera_manager.open_camera(index, fallbacks)
        if not success:
            self.error_occurred.emit(f"Failed to open camera index {index} and fallbacks.")
            return
            
        self._is_running = True
        self.status_changed.emit(True)
        self._capture_loop()

    def _capture_loop(self):
        """Internal capture loop traversing via thread execution."""
        while self._is_running:
            start_time = time.time()
            
            ret, frame = self.camera_manager.read_frame()
            if ret and frame is not None:
                self.frame_ready.emit(frame)
            else:
                self.error_occurred.emit("Failed to read frame.")
                break
                
            elapsed = time.time() - start_time
            sleep_time = max(0.01, self._frame_delay - elapsed)
            # Use QThread's non-blocking sleep 
            QThread.msleep(int(sleep_time * 1000))
            
        self._stop_internal()

    @Slot()
    def stop_camera(self):
        """External UI facing slot to stop execution cleanly without terminating QThread."""
        self._is_running = False

    def _stop_internal(self):
        """Internal teardown releasing hardware access."""
        self._is_running = False
        self.camera_manager.close_camera()
        self.status_changed.emit(False)
        logging.info("FrameWorker loop securely halted and hardware released.")
