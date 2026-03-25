import cv2
import numpy as np
import math
from typing import Tuple, Optional, Dict, Any
from src.models.result_models import DetectionResult

class WaferDetector:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._load_config()

    def _load_config(self):
        vision_cfg = self.config.get("vision", {})
        
        self.contour_cfg = vision_cfg.get("contour", {})
        self.min_area = self.contour_cfg.get("min_area", 1000)
        self.max_area_ratio = self.contour_cfg.get("max_area_ratio", 0.8)
        self.min_circularity = self.contour_cfg.get("min_circularity", 0.5)
        self.target_circularity = self.contour_cfg.get("target_circularity", 0.85)
        
        self.weights = vision_cfg.get("scoring_weights", {})
        self.w_area = self.weights.get("area_quality", 0.3)
        self.w_circ = self.weights.get("circularity_quality", 0.4)
        self.w_center = self.weights.get("center_bias", 0.2)
        self.w_size = self.weights.get("size_plausibility", 0.1)
        self.w_edge = self.weights.get("edge_penalty", 0.5)
        
        self.preproc = vision_cfg.get("preprocessing", {})
        self.blur_k = self.preproc.get("blur_kernel_size", 5)
        if self.blur_k % 2 == 0:
            self.blur_k += 1 
            
        self.thresh_mode = self.preproc.get("threshold_mode", "TRUNC")
        self.thresh_val = self.preproc.get("threshold_value", 128)
        
        self.geo_cfg = vision_cfg.get("geometry", {})
        self.edge_tol = self.geo_cfg.get("edge_clipping_tolerance_px", 5)

    def detect_wafer(self, frame: np.ndarray) -> Tuple[DetectionResult, Optional[np.ndarray]]:
        """
        Detects wafer and returns (DetectionResult, mask).
        Mask gracefully defaults to None if no target is found.
        """
        if frame is None or frame.size == 0:
            return DetectionResult(), None
            
        h, w = frame.shape[:2]
        frame_area = w * h
        frame_center = (w / 2, h / 2)
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame.copy()
        
        # Salt-and-pepper reduction
        median = cv2.medianBlur(gray, 5)
        # Deep smoothing
        blurred = cv2.GaussianBlur(median, (self.blur_k, self.blur_k), 0)
        
        # Determine environment lighting dynamically using Otsu
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphological structures to connect broken contour chunks (glare)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        morphed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
        morphed = cv2.morphologyEx(morphed, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Trace reliable contours
        edges = cv2.Canny(morphed, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        best_score = -999.0
        best_candidate = None
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            
            if area < self.min_area or area > frame_area * self.max_area_ratio:
                continue
                
            perimeter = cv2.arcLength(cnt, True)
            if perimeter == 0:
                continue
                
            circularity = 4 * math.pi * (area / (perimeter * perimeter))
            if circularity < self.min_circularity:
                continue
                
            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
                
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            dist_to_center = math.hypot(cx - frame_center[0], cy - frame_center[1])
            max_dist = math.hypot(w/2, h/2)
            center_score = 1.0 - (dist_to_center / max_dist)
            
            circ_score = 1.0 - abs(circularity - self.target_circularity)
            
            x, y, w_bb, h_bb = cv2.boundingRect(cnt)
            touches_edge = (x <= self.edge_tol or y <= self.edge_tol or 
                            x + w_bb >= w - self.edge_tol or 
                            y + h_bb >= h - self.edge_tol)
            
            edge_penalty = self.w_edge if touches_edge else 0.0
            
            ideal_area = frame_area * 0.4 
            size_score = 1.0 - min(abs(area - ideal_area) / ideal_area, 1.0)
            
            score = (self.w_area * (area / frame_area) +
                     self.w_circ * circ_score +
                     self.w_center * center_score +
                     self.w_size * size_score -
                     edge_penalty)
                     
            if score > best_score:
                best_score = score
                best_candidate = {
                    "contour": cnt,
                    "area": area,
                    "circularity": circularity,
                    "cx": cx,
                    "cy": cy,
                    "touches_edge": touches_edge,
                    "score": score
                }
                
        if not best_candidate:
            return DetectionResult(wafer_detected=False), None
            
        cnt = best_candidate["contour"]
        ellipse_major, ellipse_minor = 0.0, 0.0
        if len(cnt) >= 5:
            (ex, ey), (MA, ma), angle = cv2.fitEllipse(cnt)
            ellipse_major = MA
            ellipse_minor = ma
            radius_estimate = (MA + ma) / 4.0
        else:
            _, radius = cv2.minEnclosingCircle(cnt)
            radius_estimate = radius
            
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [cnt], -1, 255, thickness=cv2.FILLED)
        
        mask_pixels = cv2.countNonZero(mask)
        mask_coverage = mask_pixels / frame_area
        
        result = DetectionResult(
            wafer_detected=True,
            contour_found=True,
            contour_area=best_candidate["area"],
            circularity=best_candidate["circularity"],
            centroid_x=best_candidate["cx"],
            centroid_y=best_candidate["cy"],
            ellipse_major=ellipse_major,
            ellipse_minor=ellipse_minor,
            radius_estimate=radius_estimate,
            mask_coverage=mask_coverage,
            touches_boundary=best_candidate["touches_edge"],
            confidence_score=best_candidate["score"]
        )
        return result, mask
