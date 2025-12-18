import numpy as np

LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]

def eye_aspect_ratio(landmarks, eye, w, h):
    p1 = np.array([landmarks[eye[0]].x * w, landmarks[eye[0]].y * h])
    p2 = np.array([landmarks[eye[1]].x * w, landmarks[eye[1]].y * h])
    return np.linalg.norm(p1 - p2)

def detect_blink(landmarks, w, h, threshold=4.5):
    left = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
    right = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
    return (left + right) / 2 < threshold
