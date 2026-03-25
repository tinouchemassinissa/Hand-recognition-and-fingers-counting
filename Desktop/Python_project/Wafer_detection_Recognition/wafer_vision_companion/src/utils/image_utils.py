import cv2
import numpy as np

def save_image(img: np.ndarray, filepath: str) -> bool:
    """Saves image explicitly returning boolean success flag."""
    if img is None or img.size == 0:
        return False
    # CV2 imwrite boolean return maps cleanly to failure handling 
    return bool(cv2.imwrite(filepath, img))
