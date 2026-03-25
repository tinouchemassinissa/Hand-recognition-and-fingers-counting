import pytest
from pathlib import Path
from src.services.logging_service import LoggingService
from src.models.result_models import CaptureRecord

def test_logging_creation_and_append(tmp_path):
    config = {
        "storage": {
            "log_folder": str(tmp_path)
        }
    }
    logger = LoggingService(config)
    
    assert logger.csv_path.exists()
    
    record = CaptureRecord()
    record.timestamp = "20260101_101010_123"
    
    success = logger.append_capture_log(record)
    assert success == True
    
    with open(logger.csv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        
    assert len(lines) == 2 
    assert "20260101_101010_123" in lines[1]
