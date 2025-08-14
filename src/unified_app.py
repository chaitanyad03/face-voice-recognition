import cv2, mediapipe as mp
from config import DROWSY_EAR_THRESHOLD, AUDIO_SAMPLE_RATE, AUDIO_DURATION, AUDIO_INTERVAL, WINDOW_TITLE
from src.fatigue import BlinkDetector
from src.model_heuristic import HeuristicEmotion
from src.model_deepface import DeepFaceWrapper
from src.audio_emotion import AudioWorker
from src.fusion import fuse
from src.utils import get_run_logger

def run_unified():
    log, log_path = get_run_logger()
    log('[Unified] Starting app. Press q to quit.')
    log(f'Logging to: {log_path}')

    # Visual models
    try:
        deep = DeepFaceWrapper()
        use_deepface = True
        log('DeepFace available: using facial emotion model.')
    except Exception:
        deep = None
        use_deepface = False
        log('DeepFace not available: using heuristic facial emotion.')

    heur = HeuristicEmotion()

    # Audio worker
    audio = AudioWorker(interval=AUDIO_INTERVAL, duration=AUDIO_DURATION, sr=AUDIO_SAMPLE_RATE)
    audio.start()
    log('Audio worker started.')

    # Video/landmarks
    cap = cv2.VideoCapture(0)
    mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, min_detection_confidence=0.5)
    blink = BlinkDetector()

    while True:
        ok, frame = cap.read()
        if not ok:
            log('Cannot read from webcam.')
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_face.process(img_rgb)

        ear = 0.0
        face_em = 'neutral'
        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark
            h,w = frame.shape[:2]
            left = [(lm[i].x*w, lm[i].y*h) for i in [33,160,158,133,153,144]]
            right = [(lm[i].x*w, lm[i].y*h) for i in [263,387,385,362,380,373]]
            ear = blink.update(left, right)
            face_em = deep.predict(frame) if use_deepface else heur.predict_from_landmarks(lm, frame.shape)

        drowsy = ear < DROWSY_EAR_THRESHOLD and ear > 0
        voice_em = audio.last_emotion
        final = fuse(face_em, voice_em, drowsy=drowsy)

        # UI overlay
        # background panel
        cv2.rectangle(frame, (5,5), (420, 180), (0,0,0), -1)
        cv2.addWeighted(frame[5:180, 5:420], 0.5, frame[5:180, 5:420], 0, 0, frame[5:180, 5:420])

        cv2.putText(frame, f'EAR: {ear:.2f}', (15,35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        cv2.putText(frame, f'Drowsiness: {"Drowsy" if drowsy else "Alert"}', (15,65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255) if drowsy else (0,255,0), 2)
        cv2.putText(frame, f'Face: {face_em}', (15,95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,0), 2)
        cv2.putText(frame, f'Voice: {voice_em}', (15,125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f'Fused: {final}', (15,155), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        cv2.imshow(WINDOW_TITLE, frame)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

    audio.stop()
    cap.release()
    cv2.destroyAllWindows()
    log('Shutdown complete.')
