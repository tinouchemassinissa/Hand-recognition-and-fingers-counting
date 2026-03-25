import math
from typing import Dict, Any, Tuple
from src.models.result_models import DetectionResult, GeometryResult

class GeometryAnalysis:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        vision_cfg = self.config.get("vision", {})
        geo_cfg = vision_cfg.get("geometry", {})
        self.center_tolerance = geo_cfg.get("center_tolerance_px", 50)
        
    def analyze_geometry(self, frame_shape: Tuple[int, ...], detection: DetectionResult) -> GeometryResult:
        """
        Calculates centroid offsets and validates semantic geometry classes.
        Returns a concrete result class irrespective of active detection.
        """
        h, w = frame_shape[:2]
        fx = w // 2
        fy = h // 2
        
        if not detection.wafer_detected:
            return GeometryResult(
                frame_center_x=fx,
                frame_center_y=fy,
                offset_x=0,
                offset_y=0,
                offset_distance=0.0,
                centered=False,
                clipped=False,
                size_status="N/A",
                geometry_status="N/A"
            )
            
        off_x = detection.centroid_x - fx
        off_y = fy - detection.centroid_y # Mathematical Y-up for human semantics
        dist = math.hypot(off_x, off_y)
        
        centered = dist <= self.center_tolerance
        clipped = detection.touches_boundary
        
        if clipped:
            geo_status = "Clipped"
        elif not centered:
            geo_status = "Off-Center"
        else:
            geo_status = "Nominal"
            
        coverage = detection.mask_coverage
        if coverage > 0.6:
            size_status = "Fill"
        elif coverage > 0.2:
            size_status = "Standard"
        else:
            size_status = "Small"
            
        return GeometryResult(
            frame_center_x=fx,
            frame_center_y=fy,
            offset_x=off_x,
            offset_y=off_y,
            offset_distance=dist,
            centered=centered,
            clipped=clipped,
            size_status=size_status,
            geometry_status=geo_status
        )
