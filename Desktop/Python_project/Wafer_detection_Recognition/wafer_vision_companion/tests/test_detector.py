import pytest
import numpy as np
import cv2
from src.vision.wafer_detector import WaferDetector

@pytest.fixture
def base_config():
    return {
        "vision": {
            "contour": {
                "min_area": 100,
                "max_area_ratio": 0.9,
                "min_circularity": 0.5,
                "target_circularity": 0.85
            },
            "scoring_weights": {
                "area_quality": 0.3,
                "circularity_quality": 0.4,
                "center_bias": 0.2,
                "size_plausibility": 0.1,
                "edge_penalty": 0.5
            },
            "preprocessing": {
                "blur_kernel_size": 3,
                "threshold_mode": "TRUNC",
                "threshold_value": 128
            },
            "geometry": {
                "center_tolerance_px": 50,
                "edge_clipping_tolerance_px": 5
            }
        }
    }

def test_no_wafer_empty_frame(base_config):
    detector = WaferDetector(base_config)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    det, mask = detector.detect_wafer(frame)
    assert det.wafer_detected == False
    assert mask is None
    assert det.contour_area == 0.0

def test_wafer_detected_perfect_circle(base_config):
    detector = WaferDetector(base_config)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    cv2.circle(frame, (320, 240), 100, (200, 200, 200), -1)
    
    det, mask = detector.detect_wafer(frame)
    assert det.wafer_detected == True
    assert mask is not None
    assert det.centroid_x == 320
    assert det.centroid_y == 240
    assert det.circularity > 0.8

def test_invalid_contour_rejection(base_config):
    detector = WaferDetector(base_config)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    cv2.rectangle(frame, (100, 100), (500, 110), (255, 255, 255), -1)
    
    det, mask = detector.detect_wafer(frame)
    assert det.wafer_detected == False
