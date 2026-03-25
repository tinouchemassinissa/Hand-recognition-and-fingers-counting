import cv2
import os
import logging
from datetime import datetime

class Recorder:
    """Handles screenshot capture and video recording."""
    
    def __init__(self, capture_dir="data/captures", recording_dir="data/recordings"):
        self.capture_dir = capture_dir
        self.recording_dir = recording_dir
        os.makedirs(capture_dir, exist_ok=True)
        os.makedirs(recording_dir, exist_ok=True)
        
        self.writer = None
        self.recording = False
        self.recording_path = ""

    def screenshot(self, frame) -> str:
        """Save current frame to disk. Returns the file path."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(self.capture_dir, f"capture_{ts}.png")
        cv2.imwrite(path, frame)
        logging.info(f"Screenshot saved: {path}")
        return path

    def start_recording(self, frame, fps=20.0):
        """Begin writing video frames."""
        if self.recording:
            return
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.recording_path = os.path.join(self.recording_dir, f"rec_{ts}.avi")
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        self.writer = cv2.VideoWriter(self.recording_path, fourcc, fps, (w, h))
        self.recording = True
        logging.info(f"Recording started: {self.recording_path}")

    def write_frame(self, frame):
        """Write a single frame if recording."""
        if self.recording and self.writer:
            self.writer.write(frame)

    def stop_recording(self) -> str:
        """Stop recording, returns the file path."""
        if not self.recording:
            return ""
        self.recording = False
        if self.writer:
            self.writer.release()
            self.writer = None
        logging.info(f"Recording stopped: {self.recording_path}")
        return self.recording_path
