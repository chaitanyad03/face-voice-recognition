import time
import threading
import numpy as np
import sounddevice as sd
import librosa

def _audio_features(audio, sr):
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    rms = float(librosa.feature.rms(y=audio).mean())
    pitches, mags = librosa.piptrack(y=audio, sr=sr)
    pitch = 0.0
    if mags.size and np.any(mags):
        idx = int(np.argmax(mags))
        pitch = float(pitches.flatten()[idx])
    return rms, pitch

def _heuristic_audio_emotion(rms, pitch):
    # simple but effective ranges
    if rms > 0.035 and pitch > 150: return 'angry'
    if rms > 0.025 and pitch > 120: return 'happy'
    if rms < 0.010 and pitch < 95:  return 'sad'
    return 'neutral'

class AudioWorker:
    def __init__(self, interval=1.5, duration=1.2, sr=16000):
        self.interval = interval
        self.duration = duration
        self.sr = sr
        self.last_emotion = 'neutral'
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thr.start()

    def stop(self):
        self._stop.set()
        try:
            self._thr.join(timeout=2.0)
        except Exception:
            pass

    def _loop(self):
        while not self._stop.is_set():
            try:
                rec = sd.rec(int(self.duration*self.sr), samplerate=self.sr, channels=1, dtype='float32')
                sd.wait()
                audio = rec.flatten()
                rms, pitch = _audio_features(audio, self.sr)
                self.last_emotion = _heuristic_audio_emotion(rms, pitch)
            except Exception:
                self.last_emotion = 'neutral'
            # wait
            for _ in range(int(self.interval*10)):
                if self._stop.is_set(): break
                time.sleep(0.1)
