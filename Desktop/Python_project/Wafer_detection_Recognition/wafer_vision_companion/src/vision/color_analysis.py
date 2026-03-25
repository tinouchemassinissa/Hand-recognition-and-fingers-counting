import cv2
import numpy as np
from typing import Dict, Any, Optional
from src.models.result_models import DetectionResult, ColorResult

class ColorAnalysis:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
    def analyze_color(self, frame: np.ndarray, mask: Optional[np.ndarray], detection: DetectionResult) -> ColorResult:
        """
        Computes deterministic color metrics exclusively inside the generated wafer mask.
        Provides robust fallback for "no wafer" instances correctly shielding calculations.
        """
        if not detection.wafer_detected or mask is None:
            return ColorResult(color_label="None")
            
        # Ensure mask and frame match
        if frame.shape[:2] != mask.shape[:2]:
            return ColorResult(color_label="None")
            
        # Compute BGR Mean
        mean_bgr, std_bgr = cv2.meanStdDev(frame, mask=mask)
        mean_b, mean_g, mean_r = mean_bgr.flatten()
        
        # Compute HSV Mean
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mean_hsv, std_hsv = cv2.meanStdDev(hsv_frame, mask=mask)
        mean_h, mean_s, mean_v = mean_hsv.flatten()
        
        brightness = mean_v
        color_std = float(np.mean(std_bgr))
        
        # Simple Quadrant Uniformity
        x, y, w, h = cv2.boundingRect(mask)
        if w > 10 and h > 10:
            cx, cy = x + w//2, y + h//2
            
            q1, q2, q3, q4 = [np.zeros_like(mask) for _ in range(4)]
            cv2.rectangle(q1, (x, y), (cx, cy), 255, -1)
            q1 = cv2.bitwise_and(mask, q1)
            cv2.rectangle(q2, (cx, y), (x+w, cy), 255, -1)
            q2 = cv2.bitwise_and(mask, q2)
            cv2.rectangle(q3, (x, cy), (cx, y+h), 255, -1)
            q3 = cv2.bitwise_and(mask, q3)
            cv2.rectangle(q4, (cx, cy), (x+w, y+h), 255, -1)
            q4 = cv2.bitwise_and(mask, q4)
            
            means = []
            for q_mask in (q1, q2, q3, q4):
                if cv2.countNonZero(q_mask) > 10:
                    val = cv2.mean(hsv_frame, mask=q_mask)[2]
                    means.append(val)
                    
            if len(means) == 4:
                quadrant_uniformity = float(np.std(means))
            else:
                quadrant_uniformity = 0.0
        else:
            quadrant_uniformity = 0.0
            
        # Deterministic Color Label Mapping
        if brightness < 50:
            color_label = "Dark Gray"
        elif mean_s < 40 and brightness < 150:
            color_label = "Gray"
        elif mean_h > 100 and mean_h < 130 and mean_s > 40:
            color_label = "Blue-Gray"
        elif mean_h > 10 and mean_h < 30 and mean_s > 50:
            color_label = "Brownish"
        else:
            color_label = "Mixed / Unknown"
            
        return ColorResult(
            mean_r=float(mean_r),
            mean_g=float(mean_g),
            mean_b=float(mean_b),
            mean_h=float(mean_h),
            mean_s=float(mean_s),
            mean_v=float(mean_v),
            brightness=float(brightness),
            color_std=color_std,
            quadrant_uniformity=quadrant_uniformity,
            color_label=color_label
        )
