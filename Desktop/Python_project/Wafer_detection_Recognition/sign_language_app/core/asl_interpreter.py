class ASLInterpreter:
    def __init__(self):
        pass

    def interpret(self, hand_data):
        """Translates geometric states into an ASL letter string. Returns None if unknown."""
        f = hand_data["fingers"]
        lms = hand_data["lms"]
        
        # Determine exact boolean state tuple [Thumb, Index, Middle, Ring, Pinky]
        state = (f["Thumb"], f["Index"], f["Middle"], f["Ring"], f["Pinky"])
        
        def dist(p1, p2): return ((lms[p1][1] - lms[p2][1])**2 + (lms[p1][2] - lms[p2][2])**2)**0.5
            
        pinch_TI = dist(4, 8) < 40 # Thumb and Index pinch

        # Precise Boolean Mapping
        if state == (1, 1, 1, 1, 1): return " SPACE "
        if state == (0, 0, 0, 0, 0): return "A" # Fist
        if state == (1, 0, 0, 0, 0): return "A" # Fist with thumb resting on side
        if state == (0, 1, 1, 1, 1): return "B" # 4 fingers up, thumb tucked
        if state == (1, 1, 1, 1, 0): return "B" # Alternate B variant
        if state == (0, 1, 0, 0, 0): return "D" # Index up
        if state == (1, 1, 0, 0, 0): return "L" # L shape
        if state == (0, 1, 1, 0, 0): return "V" # Peace
        if state == (0, 1, 1, 1, 0): return "W" # 3 fingers
        if state == (1, 0, 0, 0, 1): return "Y" # Surf
        if state == (0, 0, 0, 0, 1): return "I" # Pinky up
        if state == (1, 1, 0, 0, 1): return "ROCK"
        if state == (0, 1, 0, 0, 1): return "ROCK"

        # Complex Pinch Checks
        if pinch_TI and state[2:] == (1, 1, 1): return "F" # F is OK sign
        if pinch_TI and state[2:] == (0, 0, 0): return "O" # O is full pinch

        return None
