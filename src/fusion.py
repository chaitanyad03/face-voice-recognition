def fuse(face_emotion, voice_emotion, drowsy=False):
    if drowsy and face_emotion not in ('happy','angry'):
        return 'tired'
    if face_emotion == voice_emotion:
        return face_emotion
    priority = ['happy','sad','angry','surprised','tired','neutral','confused','fearful','disgusted']
    if face_emotion in priority and voice_emotion in priority:
        return face_emotion if priority.index(face_emotion) <= priority.index(voice_emotion) else voice_emotion
    return face_emotion or voice_emotion or 'neutral'
