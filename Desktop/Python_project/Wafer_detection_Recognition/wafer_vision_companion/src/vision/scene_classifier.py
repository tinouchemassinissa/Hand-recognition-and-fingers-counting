from typing import Dict, Any
from src.models.result_models import DetectionResult, GeometryResult, ColorResult, SceneResult

class SceneClassifier:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
    def classify_scene(self, 
                       detection: DetectionResult, 
                       geometry: GeometryResult, 
                       color: ColorResult) -> SceneResult:
        """
        Translates raw physics/vision metrics into unified UI-ready semantic conditions.
        """
        if not detection.wafer_detected:
            return SceneResult(
                detection_status="No Wafer Detected",
                center_status="N/A",
                visibility_status="N/A",
                abnormal_flag=False,
                summary_text="Awaiting target. Ensure surface is illuminated cleanly."
            )
            
        det_status = "Wafer Found"
        if detection.confidence_score < 0.6:
            det_status += " (Low Confidence)"
            
        abnormal = False
        summary_parts = []
        
        if geometry.clipped:
            vis_status = "Partially Clipped"
            abnormal = True
            summary_parts.append("Wafer touches boundary. Shift target.")
        else:
            vis_status = "Fully Visible"
            
        center_stat = geometry.geometry_status
        if not geometry.centered:
            summary_parts.append("Wafer is off-center.")
            
        if color.quadrant_uniformity > 20.0:
            abnormal = True
            summary_parts.append("Visual non-uniformity detected.")
            
        if not summary_parts:
            summary_text = "Target locked. Metrics nominal."
        else:
            summary_text = " ".join(summary_parts)
            
        return SceneResult(
            detection_status=det_status,
            center_status=center_stat,
            visibility_status=vis_status,
            abnormal_flag=abnormal,
            summary_text=summary_text
        )
