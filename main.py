import cv2
import json
import math

from vision.face_mesh import FaceMeshDetector
from vision.head_pose import estimate_head_pose
from vision.gaze import detect_blink
from scoring.attention_score import AttentionScorer
from utils.timer import Timer


ALPHA = 0.15         
DEAD_ZONE = 3         
YAW_LIMIT = 25
PITCH_LIMIT = 18


cap = cv2.VideoCapture(0)

face_detector = FaceMeshDetector()
scorer = AttentionScorer()
timer = Timer()

events = []

smoothed_yaw = 0.0
smoothed_pitch = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w = frame.shape[:2]
    results = face_detector.process(frame)

    head_away = False
    blink = False
    multiple_faces = False
    reason = "Attentive"

    if results.multi_face_landmarks:

        if len(results.multi_face_landmarks) > 1:
            multiple_faces = True
            reason = "Multiple Faces"

        landmarks = results.multi_face_landmarks[0].landmark

        pitch, yaw, _ = estimate_head_pose(landmarks, frame.shape)

        smoothed_yaw = ALPHA * yaw + (1 - ALPHA) * smoothed_yaw
        smoothed_pitch = ALPHA * pitch + (1 - ALPHA) * smoothed_pitch

        if abs(smoothed_yaw) < DEAD_ZONE:
            smoothed_yaw = 0
        if abs(smoothed_pitch) < DEAD_ZONE:
            smoothed_pitch = 0

        blink = detect_blink(landmarks, w, h)

        left_eye = landmarks[33]
        right_eye = landmarks[263]
        nose = landmarks[1]

        eye_center_x = ((left_eye.x + right_eye.x) / 2) * w
        nose_x = nose.x * w

        eyes_forward = abs(eye_center_x - nose_x) < 25

        if abs(smoothed_yaw) > YAW_LIMIT or abs(smoothed_pitch) > PITCH_LIMIT:
            if not eyes_forward:
                head_away = True
                reason = "Looking Away"

        if blink and not head_away and not multiple_faces:
            reason = "Blinking"

        cx, cy = int(nose.x * w), int(nose.y * h)

        cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

        dx = int(100 * math.sin(math.radians(smoothed_yaw)))
        dy = int(100 * math.sin(math.radians(smoothed_pitch)))
        cv2.line(frame, (cx, cy), (cx + dx, cy - dy), (255, 0, 0), 2)

        lx, ly = int(left_eye.x * w), int(left_eye.y * h)
        rx, ry = int(right_eye.x * w), int(right_eye.y * h)
        cv2.line(frame, (lx, ly), (rx, ry), (0, 255, 255), 2)

        cv2.putText(
            frame,
            f"Yaw: {smoothed_yaw:.1f}  Pitch: {smoothed_pitch:.1f}",
            (30, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    score = scorer.update(head_away, blink, multiple_faces)

    cv2.putText(
        frame,
        f"Attention Score: {int(score)}",
        (30, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Status: {reason}",
        (30, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2
    )

    if score < 60:
        events.append({
            "time": round(timer.elapsed(), 2),
            "event": reason
        })

    cv2.imshow("Attention Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()

with open("logs/events.json", "w") as f:
    json.dump(events, f, indent=4)
