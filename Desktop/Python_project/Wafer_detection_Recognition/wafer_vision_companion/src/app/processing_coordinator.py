import numpy as np
from typing import Callable, Optional
from PySide6.QtCore import QObject, Signal, Slot

from src.vision.wafer_detector import WaferDetector
from src.vision.geometry_analysis import GeometryAnalysis
from src.vision.color_analysis import ColorAnalysis
from src.vision.scene_classifier import SceneClassifier
from src.vision.overlay_renderer import OverlayRenderer
from src.services.config_service import ConfigService

class ProcessingCoordinator(QObject):
    """
    Orchestrates the frame data sequentially isolating latency from PySide6 rendering.
    """
    frame_processed = Signal(object, object, object, object, object, object) 
    
    def __init__(self, config_service: ConfigService):
        super().__init__()
        self.config_service = config_service
        self.config = self.config_service.config
        
        self.detector = WaferDetector(self.config)
        self.geometry = GeometryAnalysis(self.config)
        self.color = ColorAnalysis(self.config)
        self.classifier = SceneClassifier(self.config)
        self.renderer = OverlayRenderer(self.config)
        
    @Slot(np.ndarray)
    def process_frame(self, frame: np.ndarray):
        # 1. Base Region
        det_result, mask = self.detector.detect_wafer(frame)
        
        # 2. Geometry Validation
        geo_result = self.geometry.analyze_geometry(frame.shape, det_result)
        
        # 3. Color Extraction Masked
        col_result = self.color.analyze_color(frame, mask, det_result)
        
        # 4. Semantic Translation
        scene_result = self.classifier.classify_scene(det_result, geo_result, col_result)
        
        # 5. Composite Graphics
        out_frame = self.renderer.render_overlay(frame, det_result, geo_result)
        
        # Route to rendering layout safely alongside original raw array 
        self.frame_processed.emit(
            out_frame, frame, 
            det_result, geo_result, col_result, scene_result
        )
