import json
import os
from pathlib import Path
from typing import Dict, Any

class ConfigService:
    def __init__(self, config_path: str = "config/app_config.json"):
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = {}
        self._load_and_validate()
        self._ensure_directories()

    def _load_and_validate(self):
        if not self.config_path.exists():
            print(f"Warning: Config file {self.config_path} not found. Using empty/defaults.")
            self.config = self._get_default_schema()
            return
            
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = json.load(f)
        except json.JSONDecodeError as e:
            print(f"Error parsing {self.config_path}: {e}. Falling back to defaults.")
            self.config = self._get_default_schema()
            
        # Basic validation (ensuring keys exist)
        defaults = self._get_default_schema()
        for section, values in defaults.items():
            if section not in self.config:
                self.config[section] = values
            elif isinstance(values, dict):
                for k, v in values.items():
                    if k not in self.config[section]:
                        self.config[section][k] = v

    def _get_default_schema(self) -> Dict[str, Any]:
        return {
            "camera": {
                "default_index": 0,
                "fallback_indices": [1, 2, 3],
                "preview_size": [640, 480],
                "processing_size": [640, 480],
                "frame_rate_cap": 30
            },
            "vision": {
                "contour": {
                    "min_area": 1000,
                    "max_area_ratio": 0.8,
                    "min_circularity": 0.5,
                    "target_circularity": 0.85
                },
                "geometry": {
                    "center_tolerance_px": 50,
                    "edge_clipping_tolerance_px": 5
                },
                "scoring_weights": {
                    "area_quality": 0.3,
                    "circularity_quality": 0.4,
                    "center_bias": 0.2,
                    "size_plausibility": 0.1,
                    "edge_penalty": 0.5
                },
                "preprocessing": {
                    "blur_kernel_size": 5,
                    "threshold_mode": "TRUNC",
                    "threshold_value": 128
                }
            },
            "storage": {
                "capture_folder": "data/captures",
                "overlay_folder": "data/overlays",
                "log_folder": "data/logs",
                "save_overlay_default": True
            }
        }

    def _ensure_directories(self):
        storage_config = self.config.get("storage", {})
        # Create base folders
        folders = [
            storage_config.get("capture_folder", "data/captures"),
            storage_config.get("overlay_folder", "data/overlays"),
            storage_config.get("log_folder", "data/logs")
        ]
        
        # Add local base folder tracking if the application runs from another cwd
        for folder in folders:
            path = Path(folder)
            if not path.exists():
                path.mkdir(parents=True, exist_ok=True)

    def get_section(self, section: str) -> Dict[str, Any]:
        return self.config.get(section, {})
