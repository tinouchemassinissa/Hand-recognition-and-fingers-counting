from ultralytics import YOLO
import cv2
import logging

class BoxTracker:
    """Barebones YOLOv8 object counter to provide raw object counts without UI lag."""
    
    def __init__(self):
        logging.getLogger("ultralytics").setLevel(logging.ERROR)
        self.model = YOLO("yolov8n.pt")
        
    def process_frame(self, frame, threshold=0.45):
        """Processes frame, returns (boxes_list, object_count)."""
        results = self.model(frame, verbose=False, conf=threshold)
        boxes_out = []
        
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                cls_id = int(box.cls[0])
                name = self.model.names[cls_id]
                boxes_out.append((x1, y1, x2, y2, name))
                
        return boxes_out, len(boxes_out)
