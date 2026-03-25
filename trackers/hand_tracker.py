import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class HandTracker:
    """Uses Google's modern MediaPipe Tasks API to track 21 3D hand joints and count fingers."""
    
    def __init__(self, max_hands=2, model_path="hand_landmarker.task"):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=max_hands
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        
        # Landmark IDs for finger tips: [Thumb, Index, Middle, Ring, Pinky]
        self.tip_ids = [4, 8, 12, 16, 20]
        
        # Hand skeleton connections
        self.connections = [
            (0,1), (1,2), (2,3), (3,4),        # Thumb
            (0,5), (5,6), (6,7), (7,8),        # Index
            (5,9), (9,10), (10,11), (11,12),   # Middle
            (9,13), (13,14), (14,15), (15,16), # Ring
            (13,17), (17,18), (18,19), (19,20),# Pinky
            (0,17)                             # Palm base
        ]

    def process_frame(self, frame):
        """Processes RGB frame, overlays skeletons, and returns (processed_frame, finger_count)."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        
        detection_result = self.detector.detect(mp_image)
        drawn_frame = frame.copy()
        total_fingers = 0
        fh, fw, _ = frame.shape
        
        if detection_result.hand_landmarks:
            for hand_idx, hand_lms in enumerate(detection_result.hand_landmarks):
                lm_list = []
                # Map floating normalized coordinates to pixel space
                for id, lm in enumerate(hand_lms):
                    cx, cy = int(lm.x * fw), int(lm.y * fh)
                    lm_list.append([id, cx, cy])
                    # Draw red joint dot
                    cv2.circle(drawn_frame, (cx, cy), 3, (0, 0, 255), -1)
                    
                # Draw green connections
                for (p1, p2) in self.connections:
                    if p1 < len(lm_list) and p2 < len(lm_list):
                        pt1 = (lm_list[p1][1], lm_list[p1][2])
                        pt2 = (lm_list[p2][1], lm_list[p2][2])
                        cv2.line(drawn_frame, pt1, pt2, (0, 255, 0), 2)
                        
                # Rotation-invariant finger counting using Euclidean distances
                fingers_up = 0
                
                def dist(p1, p2):
                    return ((lm_list[p1][1] - lm_list[p2][1])**2 + (lm_list[p1][2] - lm_list[p2][2])**2)**0.5

                # Thumb Logic: Is thumb tip (4) further from pinky MCP (17) than thumb IP (3)?
                # This works regardless of handedness or camera mirroring.
                if dist(self.tip_ids[0], 17) > dist(self.tip_ids[0] - 1, 17):
                    fingers_up += 1

                # Non-Thumb Fingers Logic: Is tip further from the wrist (0) than the PIP joint?
                for id in range(1, 5):
                    tip_idx = self.tip_ids[id]
                    pip_idx = tip_idx - 2
                    if dist(tip_idx, 0) > dist(pip_idx, 0):
                        fingers_up += 1
                        
                total_fingers += fingers_up
                
        return drawn_frame, total_fingers
