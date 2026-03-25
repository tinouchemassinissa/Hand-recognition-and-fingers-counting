import cv2
import logging
import numpy as np
from typing import List, Optional, Tuple

class CameraManager:
    """Manages the lifecycle of the physical camera using OpenCV."""
    
    def __init__(self):
        self.cap: Optional[cv2.VideoCapture] = None
        self.current_index: int = -1
        self.width = 640
        self.height = 480
        
    def enumerate_cameras(self, max_test: int = 5) -> List[int]:
        """Probes for available cameras up to max_test."""
        available = []
        for i in range(max_test):
            # Using DSHOW on Windows since standard MSMF backend can fail on some builds
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) 
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    available.append(i)
                cap.release()
        return available
        
    def open_camera(self, index: int, fallback_indices: Optional[List[int]] = None) -> bool:
        """Opens camera and sets resolution. Attempts fallbacks if failed."""
        indices_to_try = [index]
        if fallback_indices:
            indices_to_try.extend([idx for idx in fallback_indices if idx != index])
            
        for idx in indices_to_try:
            logging.info(f"Attempting to open camera {idx} with DSHOW backend")
            self.cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            
            if self.cap.isOpened():
                # Test read for validation
                ret, frame = self.cap.read()
                if ret:
                    self.current_index = idx
                    self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                    self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                    logging.info(f"Successfully opened camera {idx}")
                    return True
                else:
                    self.cap.release()
            else:
                self.cap.release()
                
        self.cap = None
        self.current_index = -1
        logging.error("Failed to open any camera.")
        return False
        
    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Reads a frame securely, guaranteeing non-blocking fallback on None."""
        if self.cap and self.cap.isOpened():
            return self.cap.read()
        return False, None
        
    def close_camera(self):
        """Releases the camera lock."""
        if self.cap:
            self.cap.release()
            self.cap = None
            self.current_index = -1
            logging.info("Camera closed and released.")
            
    def is_opened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()
