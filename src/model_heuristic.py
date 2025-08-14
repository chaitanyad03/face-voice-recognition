import math
EMOTIONS = ['neutral','happy','sad','angry','surprised','tired','confused','fearful','disgusted']

def _dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

class HeuristicEmotion:
    def predict_from_landmarks(self, lm, frame_shape):
        h, w = frame_shape[:2]
        def pt(i):
            return (lm[i].x * w, lm[i].y * h)
        # mouth openness and width
        left_corner = pt(61)
        right_corner = pt(291)
        top_lip = pt(13)
        bottom_lip = pt(14)
        mouth_width = _dist(left_corner, right_corner) + 1e-6
        mouth_open = _dist(top_lip, bottom_lip) / mouth_width
        # eyes EAR
        left_eye = [pt(i) for i in (33,160,158,133,153,144)]
        right_eye = [pt(i) for i in (263,387,385,362,380,373)]
        def ear(eye):
            A = _dist(eye[1], eye[5])
            B = _dist(eye[2], eye[4])
            C = _dist(eye[0], eye[3]) + 1e-6
            return (A + B) / (2.0 * C)
        eye_ratio = (ear(left_eye) + ear(right_eye)) / 2.0
        # brow proxy
        brow_left = pt(105); brow_right = pt(334)
        eye_left_center = pt(168); eye_right_center = pt(398)
        brow_left_dist = _dist(brow_left, eye_left_center)
        brow_right_dist = _dist(brow_right, eye_right_center)
        brow_avg = (brow_left_dist + brow_right_dist) / 2.0 / (w+h)
        score_happy = max(0.0, (mouth_width / (w*0.12)) - 0.4)
        score_surprised = max(0.0, mouth_open*3.0 + brow_avg*5.0 - 0.6)
        score_tired = max(0.0, 0.45 - eye_ratio)
        scores = {'happy': score_happy, 'surprised': score_surprised, 'tired': score_tired, 'neutral': 0.2}
        return max(scores, key=scores.get)
