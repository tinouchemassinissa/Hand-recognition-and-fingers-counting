import csv
import logging
from typing import Dict, Any
from pathlib import Path

from src.models.result_models import CaptureRecord
from src.utils.time_utils import get_session_id

class LoggingService:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        storage_cfg = self.config.get("storage", {})
        self.log_folder = Path(storage_cfg.get("log_folder", "data/logs"))
        self.log_folder.mkdir(parents=True, exist_ok=True)
        
        # Enforce exactly one CSV strictly per session instance run
        session_id = get_session_id()
        self.csv_path = self.log_folder / f"session_log_{session_id}.csv"
        
        self.fields = [
            "timestamp", "camera_index", "wafer_detected", "detection_status",
            "center_status", "clipped_status", "contour_area", "circularity",
            "centroid_x", "centroid_y", "offset_x", "offset_y", 
            "mean_r", "mean_g", "mean_b", "mean_h", "mean_s", "mean_v",
            "brightness", "color_label", "raw_image_path", "overlay_image_path"
        ]
        
        self._initialize_csv()
        
    def _initialize_csv(self):
        try:
            with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(self.fields)
            logging.info(f"Initialized single session log at: {self.csv_path}")
        except Exception as e:
            logging.error(f"Failed to initialize CSV log: {e}")

    def append_capture_log(self, record: CaptureRecord) -> bool:
        """Appends metrics distinctly formatting float precision internally."""
        try:
            row = [
                record.timestamp,
                record.camera_index,
                record.detection_result.wafer_detected,
                record.scene_result.detection_status,
                record.geometry_result.geometry_status,
                record.geometry_result.clipped,
                f"{record.detection_result.contour_area:.2f}",
                f"{record.detection_result.circularity:.4f}",
                record.detection_result.centroid_x,
                record.detection_result.centroid_y,
                record.geometry_result.offset_x,
                record.geometry_result.offset_y,
                f"{record.color_result.mean_r:.1f}",
                f"{record.color_result.mean_g:.1f}",
                f"{record.color_result.mean_b:.1f}",
                f"{record.color_result.mean_h:.1f}",
                f"{record.color_result.mean_s:.1f}",
                f"{record.color_result.mean_v:.1f}",
                f"{record.color_result.brightness:.1f}",
                record.color_result.color_label,
                record.raw_image_path,
                record.overlay_image_path
            ]
            with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(row)
            return True
        except Exception as e:
            logging.error(f"Failed to append to session log file {self.csv_path}: {e}")
            return False
