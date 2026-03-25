import cv2
import numpy as np
from typing import Tuple, Optional

class ObjectTracker:
    """Wraps OpenCV object trackers with automatic fallback."""
    
    def __init__(self):
        self.tracker = None
        self.tracking = False
        self.bbox = None

    def start_tracking(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]):
        """Initialize the best available tracker."""
        self.tracker = self._create_tracker()
        if self.tracker is None:
            return
        self.tracker.init(frame, bbox)
        self.bbox = bbox
        self.tracking = True

    def _create_tracker(self):
        """Try multiple tracker backends in order of quality."""
        factories = []
        # opencv-contrib trackers
        if hasattr(cv2, 'TrackerCSRT_create'):
            factories.append(cv2.TrackerCSRT_create)
        if hasattr(cv2, 'TrackerKCF_create'):
            factories.append(cv2.TrackerKCF_create)
        # standard opencv trackers
        if hasattr(cv2, 'TrackerMIL_create'):
            factories.append(cv2.TrackerMIL_create)
        # legacy namespace (older opencv-contrib)
        if hasattr(cv2, 'legacy'):
            if hasattr(cv2.legacy, 'TrackerCSRT_create'):
                factories.append(cv2.legacy.TrackerCSRT_create)
            if hasattr(cv2.legacy, 'TrackerMOSSE_create'):
                factories.append(cv2.legacy.TrackerMOSSE_create)

        for factory in factories:
            try:
                return factory()
            except Exception:
                continue
        return None

    def update(self, frame: np.ndarray) -> Tuple[bool, Optional[Tuple[int, int, int, int]]]:
        if not self.tracking or self.tracker is None:
            return False, None
        try:
            success, bbox = self.tracker.update(frame)
            if success:
                self.bbox = tuple(map(int, bbox))
                return True, self.bbox
        except Exception:
            pass
        self.tracking = False
        return False, None

    def reset(self):
        self.tracker = None
        self.tracking = False
        self.bbox = None
