import pytest
import numpy as np
import cv2
from src.vision.color_analysis import ColorAnalysis
from src.models.result_models import DetectionResult

@pytest.fixture
def empty_config():
    return {}

def test_empty_mask_handling(empty_config):
    analyzer = ColorAnalysis(empty_config)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    det = DetectionResult(wafer_detected=False)
    
    result = analyzer.analyze_color(frame, None, det)
    assert result.color_label == "None"
    assert result.mean_r == 0.0

def test_masked_color_statistics(empty_config):
    analyzer = ColorAnalysis(empty_config)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    
    frame[:] = (0, 0, 200) # BGR
    
    mask = np.zeros((100, 100), dtype=np.uint8)
    cv2.circle(mask, (50, 50), 20, 255, -1)
    
    det = DetectionResult(wafer_detected=True)
    
    result = analyzer.analyze_color(frame, mask, det)
    assert result.mean_r == 200.0
    assert result.mean_b == 0.0
