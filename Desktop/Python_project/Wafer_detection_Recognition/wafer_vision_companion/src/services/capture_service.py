import logging
from typing import Dict, Any, Optional
import numpy as np
from pathlib import Path

from src.models.result_models import CaptureRecord, DetectionResult, GeometryResult, ColorResult, SceneResult
from src.utils.time_utils import get_current_timestamp
from src.utils.image_utils import save_image

class CaptureService:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        storage_cfg = self.config.get("storage", {})
        
        self.capture_folder = Path(storage_cfg.get("capture_folder", "data/captures"))
        self.overlay_folder = Path(storage_cfg.get("overlay_folder", "data/overlays"))
        
        self.capture_folder.mkdir(parents=True, exist_ok=True)
        self.overlay_folder.mkdir(parents=True, exist_ok=True)
        
    def save_capture(self, 
                     raw_frame: np.ndarray, 
                     overlay_frame: Optional[np.ndarray], 
                     camera_index: int,
                     det: DetectionResult, 
                     geo: GeometryResult, 
                     col: ColorResult, 
                     scene: SceneResult,
                     save_overlay: bool = True) -> CaptureRecord:
        """
        Orchestrates saving the frame arrays to disk alongside metrics robustly handling failures.
        """
        ts = get_current_timestamp()
        
        raw_path = ""
        overlay_path = ""
        
        if raw_frame is not None:
            rp = self.capture_folder / f"raw_{ts}.jpg"
            if save_image(raw_frame, str(rp)):
                raw_path = str(rp)
                
        if save_overlay and overlay_frame is not None:
            op = self.overlay_folder / f"overlay_{ts}.jpg"
            if save_image(overlay_frame, str(op)):
                overlay_path = str(op)
                
        record = CaptureRecord(
            timestamp=ts,
            camera_index=camera_index,
            raw_image_path=raw_path,
            overlay_image_path=overlay_path,
            detection_result=det,
            geometry_result=geo,
            color_result=col,
            scene_result=scene
        )
        return record
