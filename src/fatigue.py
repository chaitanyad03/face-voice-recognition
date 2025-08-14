import math
def _eye_aspect_ratio(eye):
    def dist(a,b):
        return math.hypot(a[0]-b[0], a[1]-b[1])
    A = dist(eye[1], eye[5])
    B = dist(eye[2], eye[4])
    C = dist(eye[0], eye[3])
    if C==0: return 0.0
    ear = (A+B)/(2.0*C)
    return ear

class BlinkDetector:
    def __init__(self):
        self.ear_history = []
    def update(self, left_eye, right_eye):
        l = _eye_aspect_ratio(left_eye)
        r = _eye_aspect_ratio(right_eye)
        ear = (l + r) / 2.0
        self.ear_history.append(ear)
        if len(self.ear_history)>50:
            self.ear_history.pop(0)
        return ear
