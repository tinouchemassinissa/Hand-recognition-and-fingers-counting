import cv2
import numpy as np
import logging
from PySide6.QtCore import QObject, Signal, Slot, QThread

class CameraWorker(QObject):
    """
    Threaded camera capture worker.
    Key design: camera open/close happens ONLY inside the thread's own loop.
    The UI thread never touches cv2.VideoCapture directly.
    """
    frame_ready = Signal(np.ndarray)
    camera_opened = Signal(int)          # emits the index that successfully opened
    camera_failed = Signal(str)          # emits an error message
    available_cameras = Signal(list)     # emits list of working camera indices

    def __init__(self):
        super().__init__()
        self._running = False
        self._camera_index = 0
        self._needs_reopen = False

    @Slot(list)
    def probe_cameras(self, indices_to_test: list):
        """Quick probe of which camera indices actually return frames."""
        valid = []
        for idx in indices_to_test:
            try:
                cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                if cap.isOpened():
                    ret, frame = cap.read()
                    if ret and frame is not None and np.mean(frame) > 0.5:
                        valid.append(idx)
                    cap.release()
                else:
                    cap.release()
            except Exception:
                pass
        self.available_cameras.emit(valid)

    @Slot(int)
    def request_camera(self, index: int):
        """Request a camera switch. Actual open happens in the loop."""
        self._camera_index = index
        self._needs_reopen = True

    @Slot()
    def run(self):
        """Main capture loop — runs entirely on the worker thread."""
        self._running = True
        cap = self._try_open(self._camera_index)

        while self._running:
            # Handle camera switch requests
            if self._needs_reopen:
                self._needs_reopen = False
                if cap and cap.isOpened():
                    cap.release()
                cap = self._try_open(self._camera_index)

            # Read frame
            if cap and cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    self.frame_ready.emit(frame)
            
            QThread.msleep(30)

        # Cleanup
        if cap and cap.isOpened():
            cap.release()
        logging.info("Camera worker loop exited cleanly.")

    def _try_open(self, index: int):
        """Attempt to open a camera, trying DSHOW first then default backend."""
        for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
            try:
                cap = cv2.VideoCapture(index, backend)
                if cap.isOpened():
                    ret, _ = cap.read()
                    if ret:
                        logging.info(f"Opened camera {index} with backend {backend}")
                        self.camera_opened.emit(index)
                        return cap
                    cap.release()
            except Exception as e:
                logging.warning(f"Backend {backend} failed for camera {index}: {e}")
        
        self.camera_failed.emit(f"Could not open camera {index}")
        return None

    @Slot()
    def stop(self):
        self._running = False
