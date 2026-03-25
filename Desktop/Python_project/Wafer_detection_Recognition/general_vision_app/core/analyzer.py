import cv2
import numpy as np
from typing import Tuple

class VisionAnalyzer:
    """Analyzes shape, color, and distance of a tracked ROI."""
    
    def __init__(self, focal_length: float = 600.0, real_width_cm: float = 10.0):
        self.focal_length = focal_length
        self.real_width_cm = real_width_cm

    def analyze_roi(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> dict:
        x, y, w, h = [int(v) for v in bbox]
        fh, fw = frame.shape[:2]
        
        # Clamp to frame bounds
        x = max(0, min(x, fw - 1))
        y = max(0, min(y, fh - 1))
        w = max(1, min(w, fw - x))
        h = max(1, min(h, fh - y))
        
        roi = frame[y:y+h, x:x+w]
        if roi.size == 0:
            return {"shape": "Unknown", "color": "Unknown", "distance": 0.0}
            
        return {
            "shape": self._recognize_shape(roi),
            "color": self._recognize_color(roi),
            "distance": self._calculate_distance(w),
        }

    def _recognize_shape(self, roi: np.ndarray) -> str:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        edges = cv2.Canny(thresh, 30, 100)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return "Unknown"
            
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < 100:
            return "Unknown"
            
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)
        
        v = len(approx)
        if v == 3:
            return "Triangle"
        elif v == 4:
            bx, by, bw, bh = cv2.boundingRect(approx)
            ar = bw / float(bh) if bh > 0 else 1
            return "Square" if 0.85 <= ar <= 1.15 else "Rectangle"
        elif v == 5:
            return "Pentagon"
        elif v == 6:
            return "Hexagon"
        elif v > 6:
            area = cv2.contourArea(c)
            circ = (4 * 3.14159 * area) / (peri * peri) if peri > 0 else 0
            return "Circle" if circ > 0.7 else "Polygon"
        return "Unknown"

    def _recognize_color(self, roi: np.ndarray) -> str:
        h, w = roi.shape[:2]
        # Sample center 50% of ROI to avoid edge noise
        cy, cx = h // 4, w // 4
        center = roi[cy:cy + h // 2, cx:cx + w // 2]
        if center.size == 0:
            return "Unknown"
            
        hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
        mean_h, mean_s, mean_v = [float(x) for x in cv2.mean(hsv)[:3]]
        
        # Achromatic detection
        if mean_s < 40:
            if mean_v < 50: return "Black"
            if mean_v > 200: return "White"
            return "Gray"
        if mean_v < 40:
            return "Black"
            
        # Chromatic hue wheel (OpenCV hue: 0-179)
        if mean_h < 10 or mean_h > 165:
            return "Red"
        if 10 <= mean_h < 22:
            return "Orange"
        if 22 <= mean_h < 35:
            return "Yellow"
        if 35 <= mean_h < 78:
            return "Green"
        if 78 <= mean_h < 130:
            return "Blue"
        if 130 <= mean_h <= 165:
            return "Purple"
        return "Colored"

    def _calculate_distance(self, pixel_width: int) -> float:
        if pixel_width <= 0:
            return 0.0
        return (self.real_width_cm * self.focal_length) / pixel_width
    
    def set_calibration(self, focal_length: float, real_width_cm: float):
        self.focal_length = focal_length
        self.real_width_cm = real_width_cm
