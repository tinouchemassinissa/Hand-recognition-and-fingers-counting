import cv2

class FaceDetector:
    """Haar cascade face detection using OpenCV's bundled classifier."""
    
    def __init__(self):
        # OpenCV ships with this classifier
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.classifier = cv2.CascadeClassifier(cascade_path)
        self.enabled = False
        self.faces = []

    def detect(self, frame):
        if not self.enabled:
            return self.faces
            
        fh, fw = frame.shape[:2]
        # Downscale for massive speedup
        scale = 320.0 / fw
        new_h = int(fh * scale)
        small = cv2.resize(frame, (320, new_h))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        
        boxes = self.classifier.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)
        )
        
        self.faces = []
        for (x, y, w, h) in boxes:
            self.faces.append((int(x/scale), int(y/scale), int(w/scale), int(h/scale)))
            
        return self.faces
