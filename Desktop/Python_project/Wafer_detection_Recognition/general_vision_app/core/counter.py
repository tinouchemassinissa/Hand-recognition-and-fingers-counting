class ObjectCounter:
    """Counts unique object detections per class per session using DeepSORT tracking IDs."""
    
    def __init__(self):
        self.seen_ids = {}

    def update(self, detections: list):
        for det in detections:
            if len(det) > 7:
                label = det[5]
                obj_id = det[7]
                
                # Ignore items without a stable ID (-1)
                if obj_id != -1:
                    if label not in self.seen_ids:
                        self.seen_ids[label] = set()
                    self.seen_ids[label].add(obj_id)

    def get_summary(self) -> dict:
        summary = {label: len(ids) for label, ids in self.seen_ids.items()}
        return dict(sorted(summary.items(), key=lambda x: -x[1]))

    def reset(self):
        self.seen_ids.clear()
