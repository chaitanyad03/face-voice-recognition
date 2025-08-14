try:
    from deepface import DeepFace
    _has_deepface = True
except Exception:
    _has_deepface = False

class DeepFaceWrapper:
    def __init__(self):
        if not _has_deepface:
            raise RuntimeError('DeepFace not available.')
    def predict(self, frame_bgr):
        try:
            res = DeepFace.analyze(frame_bgr, actions=['emotion'], enforce_detection=False)
            if isinstance(res, dict):
                return res.get('dominant_emotion', 'neutral')
            # some versions return list
            if isinstance(res, list) and len(res) and isinstance(res[0], dict):
                return res[0].get('dominant_emotion', 'neutral')
            return 'neutral'
        except Exception:
            return 'neutral'
