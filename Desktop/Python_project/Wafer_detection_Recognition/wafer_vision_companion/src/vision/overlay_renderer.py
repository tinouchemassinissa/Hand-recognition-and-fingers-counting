import cv2
import numpy as np
from typing import Dict, Any, Tuple
from src.models.result_models import DetectionResult, GeometryResult

class OverlayRenderer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
    def render_overlay(self, 
                       frame: np.ndarray, 
                       detection: DetectionResult, 
                       geometry: GeometryResult) -> np.ndarray:
        """
        Renders a simple debug overlay onto the copy of the incoming frame.
        """
        out_frame = frame.copy()
        
        # Draw frame center crosshair (always visible)
        h, w = out_frame.shape[:2]
        fx, fy = geometry.frame_center_x, geometry.frame_center_y
        cv2.drawMarker(out_frame, (fx, fy), (255, 0, 0), markerType=cv2.MARKER_CROSS, markerSize=20, thickness=2)
        
        if detection.wafer_detected:
            # Draw wafer bounding representation
            cx, cy = detection.centroid_x, detection.centroid_y
            radius = int(detection.radius_estimate)
            cv2.circle(out_frame, (cx, cy), radius, (0, 255, 255), 2)
            cv2.drawMarker(out_frame, (cx, cy), (0, 0, 255), markerType=cv2.MARKER_TILTED_CROSS, markerSize=15, thickness=2)
            
            # Draw offset line
            cv2.line(out_frame, (fx, fy), (cx, cy), (255, 255, 0), 1)
            
            # Draw status text
            status = geometry.geometry_status
            cv2.putText(out_frame, f"Geometry: {status}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(out_frame, f"Coverage: {detection.mask_coverage:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(out_frame, "No Wafer Detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
        return out_frame
